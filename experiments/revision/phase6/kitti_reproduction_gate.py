import sys,json,time,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from kitti_common import *
t=time.monotonic();lockcheck();dev,ke=setup();ref=json.loads((r/'research/final/V7_DEV_RESULTS.json').read_text())
rows=[];f=p/'C3_gate.json'
if f.exists():rows=json.loads(f.read_text())['conditions']
def save(status):write('C3_gate.json',{'status':status,'conditions':rows,'seconds_this_session':time.monotonic()-t,'lock':lockcheck(),'reference_limitation':'V7_DEV_RESULTS.json contains only pooled KITTI results. Historical BoT-SORT paper table is the declared 20-sequence subset, not the 21-sequence dev row. No exact per-sequence reference in this canonical file; classify all subsequent KITTI analyses as new baseline even if pooled values match.'})
for det in ['yolov8','rtdetr']:
 hist=ref['kitti_train_'+det]
 for host,suffix in [('bytetrack',''),('ocsort','@trk:ocsort'),('botsort','@trk:botsort')]:
  for arm in ['NATIVE','V7f']:
   sysname=arm+suffix
   if any(x['detector']==det and x['system']==sysname and x['status']=='DONE' for x in rows):continue
   start=time.monotonic();arr=track(dev,ke,det,sysname,host);q=metrics(ke,arr);refcell=hist.get(sysname) if host!='botsort' else None
   diffs=[] if refcell else None
   if refcell:
    for k,v in refcell.items():
     if round(q['pooled'][k],3)!=v:diffs.append({'metric':k,'reference':v,'obtained':q['pooled'][k]})
   row={'detector':det,'host':host,'system':sysname,'status':'DONE','designation':'new baseline','reference':refcell,'pooled_differences':diffs,'pooled_match_to_published_precision':not diffs if diffs is not None else None,'metrics':q,'seconds':time.monotonic()-start}
   rows.append(row);save('RUNNING');print('KITTI GATE',det,sysname,'new baseline',q['pooled']['HOTA_avg'],flush=True)
assert len(rows)==12;save('NEW BASELINE');print('C3 COMPLETE, NEW BASELINE, LOCK 12',flush=True)
