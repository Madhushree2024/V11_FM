"""Column-wise rim envelopes: broad rims are one band, not several peaks."""
import cv2
import numpy as np
from bisect import bisect_left, bisect_right


# How far a seam must fall from the rim level toward the dark floor to count as
# a gap between two rims. Blur and compression make real seams shallower.
SEAM_DEPTH = .40


def _trace_rim_bands(gray, settings, scale, surface_regions=(), cutoff_fraction=.30):
    """Trace locally contrasting bands through sampled image columns.

    A low relative threshold retains moderately dark grain inside a bright rim;
    a valley near the surrounding dark level separates two neighboring rims.
    Narrow vertical bridges cannot merge tracks supported by most other columns.
    """
    height, width = gray.shape
    if height < 3 or width < 8:
        return []
    columns = np.unique(np.linspace(0, width-1, min(96, width), dtype=int))
    # Median along x suppresses grain without averaging thin rims vertically.
    horizontal_radius = max(2, round(8*scale))
    sampled = np.column_stack([
        np.median(gray[:, max(0, x-horizontal_radius):min(width, x+horizontal_radius+1)], axis=1)
        for x in columns]).astype(np.uint8)
    residual = np.abs(gray[:, columns].astype(np.int16)-sampled.astype(np.int16))
    threshold = max(8., 60*settings.prominence, 2.5*float(np.median(residual)))
    window = max(9, round(settings.min_gap*scale*4)) | 1
    background = cv2.morphologyEx(sampled, cv2.MORPH_OPEN, np.ones((window, 1), np.uint8))
    maximum = cv2.dilate(sampled, np.ones((window, 1), np.uint8))
    cutoff = background.astype(np.float32) + np.maximum(
        threshold, cutoff_fraction*(maximum.astype(np.float32)-background))
    mask = sampled.astype(np.float32) >= cutoff
    # Close only tiny shallow grooves: a valley at the actual dark background
    # level remains a separating gap, even when it is just one pixel high.
    max_groove = max(1, round(2*scale))
    for ci in range(len(columns)):
        changes = np.diff(np.r_[False, mask[:,ci], False].astype(np.int8))
        starts, ends = np.flatnonzero(changes==1), np.flatnonzero(changes==-1)
        for a,b in zip(ends[:-1],starts[1:]):
            if cutoff_fraction <= .30 and b-a <= max_groove and np.all(sampled[a:b,ci] >= background[a:b,ci].astype(float)+threshold):
                mask[a:b,ci] = True
    max_thickness = max(6, min(width*.30, window-1))
    jump = max(2.5, min(10., settings.min_gap*scale*.45))
    max_missing = max(1, round(len(columns)*.06))
    tracks, finished = [], []
    required_support = len(columns)*.75
    for index, x in enumerate(columns):
        change = np.diff(np.r_[False, mask[:, index], False].astype(np.int8))
        tops, bottoms = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
        runs = [(int(a), int(b)) for a,b in zip(tops,bottoms) if b-a <= max_thickness]
        expired = [t for t in tracks if index-t['last'] > max_missing+1]
        finished.extend(t for t in expired if len(t['points']) >= required_support)
        tracks = [t for t in tracks if index-t['last'] <= max_missing+1]
        assigned, assigned_tracks = set(), set()
        centers = [(a+b-1)/2 for a,b in runs]
        # Only compare nearby runs. A dense all-to-all assignment matrix grows
        # quadratically with panorama height and is unnecessary for ordered rims.
        pairs = []
        for ti,track in enumerate(tracks):
            limit = jump*min(2,index-track['last'])
            lo = bisect_left(centers,track['center']-limit)
            hi = bisect_right(centers,track['center']+limit)
            pairs.extend((abs(track['center']-centers[ri]),ti,ri) for ri in range(lo,hi))
        for distance,ti,ri in sorted(pairs):
            if ti in assigned_tracks or ri in assigned:
                continue
            a,b = runs[ri]
            track = tracks[ti]
            track['points'].append((index,int(x),a,b))
            track.update(last=index,center=(a+b-1)/2)
            assigned_tracks.add(ti)
            assigned.add(ri)
        for ri,(a,b) in enumerate(runs):
            # A later start cannot acquire the required cross-image support.
            if ri not in assigned and len(columns)-index >= required_support:
                tracks.append({'last':index,'center':(a+b-1)/2,'points':[(index,int(x),a,b)]})
    bands = []
    for track in finished+tracks:
        points = np.asarray(track['points'], dtype=int)
        if len(points) < len(columns)*.75:
            continue
        xs, tops, bottoms = points[:,1], points[:,2], points[:,3]
        # This pass validates broad bands; isolated texture runs must not
        # become rims. Existing thin-rim detections remain in the main detector.
        if np.median(bottoms-tops) < max(3, round(8*scale)):
            continue
        if xs.min() > width*.20 or xs.max() < width*.80:
            continue
        central = (xs >= width*.28) & (xs < width*.72)
        if np.count_nonzero(central) < np.count_nonzero((columns >= width*.28)&(columns < width*.72))*.75:
            continue
        # Both boundaries must be backed by darker neighboring pixels. This
        # rejects a one-sided step into blank panorama padding or a plate face.
        contrast = []
        for ci, x, a, b in points:
            margin = max(3, round(35*scale))
            above = sampled[max(0,a-margin):a,ci]
            below = sampled[b:min(height,b+margin),ci]
            if not len(above) or not len(below):
                contrast.append(False)
                continue
            inside = float(np.median(sampled[a:b,ci]))
            contrast.append(inside-max(float(np.mean(above)),float(np.mean(below))) >= threshold)
        if np.mean(contrast) < .75:
            continue
        centers = (tops+bottoms-1)/2
        row = int(round(float(np.median(centers[central]))))
        if any(top <= row < bottom for top,bottom in surface_regions):
            continue
        bands.append({'row':row,'columns':xs,'tops':tops,'bottoms':bottoms,'central':central})
    return sorted(bands, key=lambda band:band['row'])


def _band_overlap(first, second):
    shared, ai, bi = np.intersect1d(first['columns'], second['columns'], return_indices=True)
    if len(shared) < min(len(first['columns']),len(second['columns']))*.6:
        return False
    overlap = np.maximum(0, np.minimum(first['bottoms'][ai],second['bottoms'][bi])
                         - np.maximum(first['tops'][ai],second['tops'][bi]))
    smaller = np.minimum(first['bottoms'][ai]-first['tops'][ai],
                         second['bottoms'][bi]-second['tops'][bi])
    return np.mean(overlap/np.maximum(smaller,1)) >= .60


def _coherent_seam_points(x, path, scale):
    x,path=np.asarray(x,dtype=float),np.asarray(path,dtype=float)
    if len(x)<3:
        return np.zeros(len(x),dtype=bool)
    keep=np.ones(len(x),dtype=bool)
    tolerance=max(2,round(4*scale))
    for _ in range(3):
        if np.count_nonzero(keep)<3:
            break
        curve=np.polynomial.Polynomial.fit(x[keep],path[keep],2)
        errors=np.abs(path-curve(x))
        keep=errors<=max(tolerance,float(np.percentile(errors,75))*1.5)
    return np.abs(path-curve(x))<=tolerance


def _separating_gap(gray, upper, lower, settings, scale):
    """A faint gap can separate rims when darker portions corroborate it."""
    shared, ai, bi = np.intersect1d(upper['columns'],lower['columns'],return_indices=True)
    if len(shared) < min(len(upper['columns']),len(lower['columns']))*.60:
        return True
    window = max(9,round(settings.min_gap*scale*4))|1
    combined = lower['bottoms'][bi]-upper['tops'][ai]
    if np.median(combined) > min(gray.shape[1]*.30,window-1):
        return True
    anchors, shallow_grooves, seam_positions = [], [], []
    for x,i,j in zip(shared,ai,bi):
        top,bottom = int(upper['bottoms'][i]),int(lower['tops'][j])
        if bottom <= top:
            anchors.append(False)
            shallow_grooves.append(False)
            seam_positions.append(float("nan"))
            continue
        outer_top = int(upper['tops'][i])
        outer_bottom = int(lower['bottoms'][j])
        context = gray[max(0,outer_top-window):min(len(gray),outer_bottom+window),x]
        floor = float(np.percentile(context,10))
        upper_level = float(np.median(gray[upper['tops'][i]:upper['bottoms'][i],x]))
        lower_level = float(np.median(gray[lower['tops'][j]:lower['bottoms'][j],x]))
        radius = max(1,round(4*scale))
        gap_profile = np.median(gray[top:bottom,max(0,x-radius):min(gray.shape[1],x+radius+1)],axis=1)
        # Use the darkest coherent row, rather than the average of a gap box
        # that can include sloping rim material on either side.
        gap = float(np.min(gap_profile))
        seam_positions.append(top+int(np.argmin(gap_profile)))
        shallow_grooves.append(bottom-top <= max(1,round(2*scale))
                               and gap > floor+max(8.,60*settings.prominence))
        anchors.append(gap <= floor+SEAM_DEPTH*(min(upper_level,lower_level)-floor))
    if np.mean(shallow_grooves) >= .75:
        return False
    if .20 <= np.mean(anchors) < .60:
        finite=np.isfinite(seam_positions)
        coherent=np.zeros(len(shared),dtype=bool)
        coherent[finite]=_coherent_seam_points(shared[finite],np.asarray(seam_positions)[finite],scale)
        anchors=np.asarray(anchors)&coherent
    return np.mean(anchors) >= .20


def _merge_bands(upper, lower, width):
    points = {}
    for band in (upper,lower):
        for x,a,b in zip(band['columns'],band['tops'],band['bottoms']):
            x,a,b = int(x),int(a),int(b)
            if x in points:
                a,b = min(a,points[x][0]),max(b,points[x][1])
            points[x] = (a,b)
    columns = np.asarray(sorted(points),dtype=int)
    tops = np.asarray([points[x][0] for x in columns],dtype=int)
    bottoms = np.asarray([points[x][1] for x in columns],dtype=int)
    central = (columns >= width*.28)&(columns < width*.72)
    row = int(round(float(np.median(((tops+bottoms-1)/2)[central]))))
    return {'row':row,'columns':columns,'tops':tops,'bottoms':bottoms,'central':central}


def _expand_band_envelopes(gray, bands, settings, scale):
    """Restore broad rim material around partial fine traces without crossing neighbors."""
    if not bands:
        return bands
    height,width = gray.shape
    columns = np.unique(np.concatenate([band['columns'] for band in bands]))
    radius = max(2,round(8*scale))
    sampled = np.column_stack([np.median(gray[:,max(0,x-radius):min(width,x+radius+1)],axis=1)
                               for x in columns]).astype(np.uint8)
    window = max(9,round(settings.min_gap*scale*4))|1
    floor = cv2.morphologyEx(sampled,cv2.MORPH_OPEN,np.ones((window,1),np.uint8))
    peak = cv2.dilate(sampled,np.ones((window,1),np.uint8))
    threshold = max(8.,60*settings.prominence)
    cutoff = floor.astype(float)+np.maximum(threshold,.30*(peak.astype(float)-floor))
    mask = sampled >= cutoff
    centers = [(b['tops']+b['bottoms']-1)/2 for b in bands]
    expanded = []
    for index,band in enumerate(bands):
        tops,bottoms = band['tops'].copy(),band['bottoms'].copy()
        for pi,x in enumerate(band['columns']):
            ci = int(np.searchsorted(columns,x))
            own = centers[index][pi]
            low,high = max(0,int(tops[pi])-window),min(height,int(bottoms[pi])+window)
            if index:
                prev = float(np.interp(x,bands[index-1]['columns'],centers[index-1]))
                low = max(low,int(np.ceil((prev+own)/2)))
            if index+1 < len(bands):
                following = float(np.interp(x,bands[index+1]['columns'],centers[index+1]))
                high = min(high,int(np.floor((own+following)/2))+1)
            a,b = int(tops[pi]),int(bottoms[pi])
            while a>low and mask[a-1,ci]:
                a-=1
            while b<high and mask[b,ci]:
                b+=1
            tops[pi],bottoms[pi] = a,b
        row = int(round(float(np.median(((tops+bottoms-1)/2)[band['central']]))))
        expanded.append({**band,'row':row,'tops':tops,'bottoms':bottoms})
    return expanded


def _split_interior_gap(gray, band, settings, scale):
    """Recover a coherent shadow seam hidden inside an otherwise broad band.

    Fine thresholding can miss a weak seam and instead split on surface streaks.
    Search for a spatially supported internal valley, then require the same dark
    corroboration and shallow-groove rejection used for neighboring rim bands.
    """
    thickness = band['bottoms']-band['tops']
    if np.median(thickness) < max(12,settings.min_gap*scale*1.5):
        return [band]
    indices = np.unique(np.linspace(0,len(band['columns'])-1,min(48,len(band['columns'])),dtype=int))
    radius = max(1,round(4*scale))
    minimum = max(3,round(8*scale))
    threshold = max(8.,60*settings.prominence)
    search = max(2,round(8*scale))
    profiles = []
    reference=float(np.percentile(thickness,75))
    complete=thickness>=reference*.85
    infer=np.count_nonzero(complete)>=len(thickness)*.60
    if infer:
        top_curve=np.polynomial.Polynomial.fit(band['columns'][complete],band['tops'][complete],2)
        bottom_curve=np.polynomial.Polynomial.fit(band['columns'][complete],band['bottoms'][complete],2)
    for i in indices:
        x,a,b = int(band['columns'][i]),int(band['tops'][i]),int(band['bottoms'][i])
        if infer and not complete[i]:
            proposed_a=max(0,min(a,round(float(top_curve(x)))))
            proposed_b=min(len(gray),max(b,round(float(bottom_curve(x)))))
            inside=float(np.median(gray[a:b,x]))
            context=gray[max(0,proposed_a-10):min(len(gray),proposed_b+10),x]
            floor=float(np.percentile(context,10))
            extensions=np.r_[gray[proposed_a:a,x],gray[b:proposed_b,x]]
            if len(extensions) and np.mean(extensions>=floor+max(threshold,.30*(inside-floor)))>=.75:
                a,b=proposed_a,proposed_b
        profile = np.median(gray[a:b,max(0,x-radius):min(gray.shape[1],x+radius+1)],axis=1)
        profiles.append((x,a,b,profile))
    best = None
    for fraction in np.linspace(.20,.80,13):
        points,prominences = [],[]
        for x,a,b,profile in profiles:
            expected = round((b-a)*fraction)
            low,high = max(minimum,expected-search),min(len(profile)-minimum,expected+search+1)
            if high<=low:
                continue
            row = low+int(np.argmin(profile[low:high]))
            margin = max(4,round(16*scale))
            above = profile[max(0,row-margin):row]
            below = profile[row+1:min(len(profile),row+margin+1)]
            if not len(above) or not len(below):
                continue
            flank = min(float(np.max(above)),float(np.max(below)))
            depth = flank-float(profile[row])
            if depth<threshold:
                continue
            half_level = (flank+float(profile[row]))/2
            start,end = row,row+1
            while start>minimum and profile[start-1]<=half_level:
                start-=1
            while end<len(profile)-minimum and profile[end]<=half_level:
                end+=1
            if start<minimum or len(profile)-end<minimum:
                continue
            points.append((x,a,a+start,a+end,b))
            prominences.append(depth)
        if len(points)<len(profiles)*.75:
            continue
        points=np.asarray(points,dtype=int)
        # A seam must follow one smooth path. Otherwise isolated deep grain
        # marks can pull the search away from a shallow streak onto another row.
        path=(points[:,2]+points[:,3]-1)/2
        coherent=_coherent_seam_points(points[:,0],path,scale)
        points=points[coherent]
        prominences=np.asarray(prominences)[coherent]
        if len(points)<len(profiles)*.75:
            continue
        columns=points[:,0]
        central=(columns>=gray.shape[1]*.28)&(columns<gray.shape[1]*.72)
        required_central=sum(gray.shape[1]*.28<=p[0]<gray.shape[1]*.72 for p in profiles)
        if np.count_nonzero(central)<required_central*.75:
            continue
        upper={'columns':columns,'tops':points[:,1],'bottoms':points[:,2],'central':central}
        lower={'columns':columns,'tops':points[:,3],'bottoms':points[:,4],'central':central}
        if not _separating_gap(gray,upper,lower,settings,scale):
            continue
        # Prefer evidence across the image to one very deep but localized mark.
        score=len(points)/len(profiles)+float(np.median(np.minimum(prominences,80)))/255
        if best is None or score>best[0]:
            for child in (upper,lower):
                child['row']=int(round(float(np.median(((child['tops']+child['bottoms']-1)/2)[central]))))
            best=(score,[upper,lower])
    return best[1] if best else [band]


def find_rim_bands(gray, settings, scale, surface_regions=()):
    """Combine broad envelopes with finer gap traces, corroborated by dark gaps."""
    # Bridge short horizontal dark patches only in the analysis image. A
    # vertical gap between plates remains dark because the kernel has one row.
    # Replicated borders avoid extending a one-sided reflection to a crop edge.
    original = gray
    span = max(3, round(gray.shape[1]*.10)) | 1
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                            np.ones((1,span),np.uint8),
                            borderType=cv2.BORDER_REPLICATE)
    broad = _trace_rim_bands(gray,settings,scale,surface_regions,.30)
    # Repair can brighten neighboring material and hide a dim fine trace.
    # Retain original-image traces; use repaired traces only to recover holes.
    fine = _trace_rim_bands(original,settings,scale,surface_regions,.60)
    for recovered in _trace_rim_bands(gray,settings,scale,surface_regions,.60):
        if not any(_band_overlap(recovered, band) for band in fine):
            fine.append(recovered)
    fine.sort(key=lambda band:band['row'])
    refined = []
    for band in fine:
        if refined and not _separating_gap(gray,refined[-1],band,settings,scale):
            refined[-1] = _merge_bands(refined[-1],band,gray.shape[1])
        else:
            refined.append(band)
    # A partial fine trace must not replace a complete broad envelope: doing
    # so leaves old brightness peaks on the other half as duplicate rims.
    for band in broad:
        matches = [i for i,other in enumerate(refined) if _band_overlap(band,other)]
        if len(matches) <= 1:
            if matches:
                refined.pop(matches[0])
            refined.append(band)
    refined = sorted(refined,key=lambda band:band['row'])
    expanded = _expand_band_envelopes(gray,refined,settings,scale)
    split = []
    for band in expanded:
        split.extend(_split_interior_gap(gray,band,settings,scale))
    return sorted(split,key=lambda band:band['row'])


def _merge_untraced_peaks(gray, rows, bands, settings, scale):
    """Merge unsupported brightness duplicates inside one connected bright body.

    Traced rims have already been handled. Untraced peaks still need a coherent
    dark separation; a few disconnected grain marks are not sufficient evidence.
    """
    if len(rows)<2:
        return rows
    mask=(gray>settings.brightness).astype(np.uint8)
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    width=gray.shape[1]
    left,right=int(width*.28),int(width*.72)
    half=max(1,round(4*scale))
    columns=np.unique(np.linspace(0,width-1,min(96,width),dtype=int))
    central=(columns>=width*.28)&(columns<width*.72)
    def component(row):
        local=labels[max(0,row-half):min(len(gray),row+half+1),left:right]
        ids,counts=np.unique(local[local>0],return_counts=True)
        if not len(ids):return 0
        label=int(ids[np.argmax(counts)])
        x,_,w,_,_=stats[label]
        return label if x<=width*.20 and x+w>=width*.80 else 0
    merged=[int(rows[0])]
    for row in rows[1:]:
        row=int(row)
        previous=merged[-1]
        label=component(previous)
        if not label or label!=component(row) or any(previous<b['row']<row for b in bands):
            merged.append(row)
            continue
        upper={'columns':columns,'tops':np.full(len(columns),max(0,previous-half)),
               'bottoms':np.full(len(columns),previous+half+1),'central':central}
        lower={'columns':columns,'tops':np.full(len(columns),row-half),
               'bottoms':np.full(len(columns),min(len(gray),row+half+1)),'central':central}
        if _separating_gap(gray,upper,lower,settings,scale):
            merged.append(row)
        else:
            merged[-1]=round((previous+row)/2)
    return merged


def reconcile_rim_bands(existing, bands, gray=None, settings=None, scale=None):
    """Replace peaks inside a supported envelope with its single center row."""
    remaining = []
    for row in existing:
        contained = False
        for band in bands:
            selected = band['central']
            # Brightness peaks are representative image rows. Require support
            # across central columns rather than just bounding-box overlap.
            support = np.mean((band['tops'][selected]-1 <= row)
                              & (row < band['bottoms'][selected]+1))
            if support >= .25:
                contained = True
                break
        if not contained:
            remaining.append(int(row))
    if gray is not None and settings is not None and scale is not None:
        remaining=_merge_untraced_peaks(gray,remaining,bands,settings,scale)
    return sorted(set(remaining+[int(band['row']) for band in bands]))
