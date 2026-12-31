"""Offline replay and controlled omissions/duplicates on saved grayscale scans."""
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import json
import sys
import cv2
import numpy as np
import counter
import verify_rims
import yolo_validation as yolo

original = yolo.validate

def exercise(image, traces, instances, separation):
    kept, info = original(image, traces, instances, separation)
    assert info['status']=='ok'
    assert all(t in kept for t in traces if not t.uncertain)
    stats = dict(removed=0, restored=0, injected=0, suppressed=0)
    for i in range(1,len(traces)-1):
        t = traces[i]
        trial, log = original(image, traces[:i]+traces[i+1:], instances, separation)
        stats['removed'] += 1
        if log['recovered']:
            if len(log['recovered'])!=1 or abs(log['recovered'][0]['row']-t.row)>12:
                print('Unexpected recovery',key,t.row,log['recovered'],flush=True)
                raise AssertionError
            assert len(trial)==len(traces)
            stats['restored'] += 1
        if t.uncertain or traces[i+1].row-t.row < 25:
            continue
        fake = replace(t, row=t.row+5, points=tuple((x,y+5) for x,y in t.points),uncertain=True,votes=5)
        trial, log = original(image,traces[:i+1]+[fake]+traces[i+1:],instances,separation)
        stats['injected'] += 1
        assert t in trial
        stats['suppressed'] += int(fake not in trial)
    results[key]=stats
    return kept,info

if __name__=='__main__':
    cv2.setNumThreads(2)
    root=Path(sys.argv[1] if len(sys.argv)>1 else '../v11_F9_W/verification')
    dest=Path('verification/bidirectional')
    results={}
    for folder in ['small','corrected','newtests','tracking','camera','porous','scan-review']:
        for path in (root/folder).glob('*/'+('strip.npy' if folder=='camera' else 'raw.npy')):
            key=path.parent.name
            ref=Path('verification')/key/'result.json'
            if not ref.exists():
                continue
            old=json.loads(ref.read_text())
            im=np.load(path)
            d=dest/key
            d.mkdir(parents=True,exist_ok=True)
            with patch.object(yolo,'validate',exercise):
                r=counter.render_scan(d,[0.],[0.],[True],dict(width=960,height=len(im)),counter.Settings(**old['settings']),d,key,panorama=im,endpoint=0,ridge_config=old['ridge_details'].get('camera_config'))
            verify_rims.verify(r)
            assert key in results, (key,r['ridge_details']['yolo'])
            for field in ['count','edge_rows','rim_paths','line_votes']:
                assert old[field]==json.loads(json.dumps(r[field])),(key,field)
            results[key]['count']=r['count']
            results[key]['flags_changed']=old['uncertain_rims']!=r['uncertain_rims']
            (dest/'summary.json').write_text(json.dumps(results,indent=2))
            print(key,results[key],flush=True)
    assert results
    print(len(results),{k:sum(v[k] for v in results.values()) for k in next(iter(results.values()))})

