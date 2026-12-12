import os,sys,pathlib,hashlib,json,importlib.util,time,contextlib,io,types,numpy as np
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase5';e=pathlib.Path(os.environ['ACMOT_EXT']);start=time.monotonic()
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items())
fetch=json.loads((p/'adaptive_fetch.json').read_text())
for x in fetch['files']:assert hashlib.sha256((p/'adaptive_source'/x['path']).read_bytes()).hexdigest()==x['sha256']
# Unique package name so no collisions with other trackers.
pkg=types.ModuleType('adaptive_pinned');pkg.__path__=[str(p/'adaptive_source/trackers/bytetrack')];sys.modules[pkg.__name__]=pkg
from adaptive_pinned.byte_tracker import BYTETracker
from tools.v7.mot17_eval_v7 import load_mot17_eval
sp=importlib.util.spec_from_file_location('motrunner',r/'tools/v7/external/mot17_bytetrack_v7.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text());raw=m.load_stream('st',ann);me=load_mot17_eval();seq=me.SEQS;keys=['HOTA','DetA','AssA','MOTA','IDF1','FP','FN','IDS']
old=d/'phase1/runs';root=p/'adaptive_runs';rows=[]
plan={'commit':fetch['commit'],'method':'Author tracker unchanged, published track.py defaults track_thresh=.3 (det_thresh=.4), match_thresh=.7, track_buffer=30, asso=iou, mot20=False, GMC=False for pixel-free apples-to-apples comparison. MOT17 sequence names do not activate author MOT16-specific thresholds. Exact emitted st candidate row order preserved (no sorting), identical clipped transform as frozen comparison. Same writer as official host: 2 decimal xywh/conf; area>100, width/height<=1.6. No learned module invoked; no images or features. This is an accessible box-only implementation comparison, not a reproduction of the published full pipeline.','bootstrap':'Adaptive minus native official; SCL minus Adaptive; paired same sequence resamples 10000 default_rng(42), pooled TrackEval recomputed.'}
def save():
 f=p/'adaptive_mot17_results.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps({'protocol':plan,'conditions':rows,'seconds':time.monotonic()-start},indent=2)+'\n');os.replace(tmp,f)
(p/'adaptive_mot17_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
def boot(A,B):
 ma=me.combine([A[s] for s in seq]);mb=me.combine([B[s] for s in seq]);rng=np.random.default_rng(42);cache={};v=np.empty((10000,len(keys)))
 for i in range(10000):
  idx=tuple(rng.integers(0,len(seq),len(seq)))
  if idx not in cache:
   a=me.combine([A[seq[j]] for j in idx]);b=me.combine([B[seq[j]] for j in idx]);cache[idx]=[b[k]-a[k] for k in keys]
  v[i]=cache[idx]
 return {k:dict(diff=mb[k]-ma[k],ci_lo=float(np.percentile(v[:,i],2.5)),ci_hi=float(np.percentile(v[:,i],97.5)),p_le0=float((v[:,i]<=0).mean()),p_ge0=float((v[:,i]>=0).mean())) for i,k in enumerate(keys)}
for tf in ['identity','scale05']:
 st=time.monotonic();name='Adaptive_'+tf;out=root/'MOT17-val'/name/'data';assert not out.exists();out.mkdir(parents=True)
 q={'transform':tf,'status':'RUNNING'};rows.append(q);save()
 for s in seq:
  args=types.SimpleNamespace(track_thresh=.3,track_buffer=30,match_thresh=.7,mot20=False,use_gmc=False,asso='iou')
  tr=BYTETracker(args,frame_rate=30);lines=[];n=0
  for im in ann['images']:
   if im['file_name'].split('/')[0]!=s:continue
   n+=1;a=raw[im['file_name']].copy()
   if tf=='scale05':a[:,4]=m.TRANSFORMS[tf](np.clip(a[:,4],1e-6,1-1e-6))
   tracks=tr.update(a,None)
   for t in tracks:
    x,y,w,h=t.tlwh
    if w*h<=100 or w/max(h,1e-9)>1.6:continue
    lines.append(f"{im['frame_id']},{t.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{t.score:.2f},-1,-1,-1\n")
  (out/f'{s}.txt').write_text(''.join(lines));print(name,s,n,len(lines),flush=True)
 na='BY_official_st_BASELINE' if tf=='identity' else 'BY_official_st_NATIVE_t_scale05';sc='BY_official_st_V7f' if tf=='identity' else 'BY_official_st_V7f_t_scale05'
 with contextlib.redirect_stdout(io.StringIO()):
  q['adaptive']=me.table(root,[name])[name];q['native']=me.table(old,[na])[na];q['scl']=me.table(old,[sc])[sc]
  A=me.evaluate(root,name);N=me.evaluate(old,na);S=me.evaluate(old,sc);q['adaptive_minus_native']=boot(N,A);q['scl_minus_adaptive']=boot(A,S)
 q['status']='PASS';q['seconds']=time.monotonic()-st;save();print('RESULT',tf,q['adaptive']['pooled'],q['scl_minus_adaptive']['HOTA'],flush=True)
assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());print('B1 PASS LOCK',len(lock),flush=True)
