"""Offline detector replay of the six problem scans. No hardware or tally access."""
from live import recover_camera_step,IncrementalPanorama,camera_config
from pathlib import Path
import cv2,numpy as np,counter,json,glob
cv2.setNumThreads(2)
for key in ['5d4d','bfa0','d1c1','a3c9','95af','561d','4efa']:
 f=glob.glob('data/'+key+'*/result.json')[0];r=json.load(open(f));times=r['browser_frames']
 cap=cv2.VideoCapture(f[:-11]+'live_scan.avi');prev=None;shifts=[]
 settings=counter.Settings(**r['settings'])
 x0,x1=round(settings.left*9.6),round(settings.right*9.6)
 while True:
  ok,im=cap.read()
  if not ok:break
  gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);i=len(shifts)
  if prev is None:
   pan=IncrementalPanorama(im[:,x0:x1]);shift=0
  else:
   dy,ok=counter.estimate_live_motion(prev,gray,x0,x1)
   if abs(dy)<1:
    fixed=recover_camera_step(prev,gray,x0,x1,shifts,times[i-1],times[i])
    if fixed:print(key,i,fixed,flush=True);dy=fixed
   shift=shifts[-1]+dy
  shifts.append(shift);pan.add(im[:,x0:x1],shift,i);prev=gray
 strip,endpoint,_=pan.snapshot()
 out=Path('verification/live')/key;out.mkdir(parents=True,exist_ok=True)
 result=counter.render_scan(out,shifts,r['frame_timestamps_seconds'],[True]*len(shifts),r['video'],settings,out,'live_scan.avi',panorama=strip,endpoint=endpoint,ridge_config=camera_config(strip,960))
 print(key,result['count'],result['edge_rows'],result['ridge_details']['yolo']['suppressed'],flush=True)

 assert result['count']==25,key
