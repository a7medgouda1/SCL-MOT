import os,sys,pathlib,hashlib,json,time,traceback,contextlib,io,numpy as np,shutil
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase3';t=time.monotonic()
root=pathlib.Path(__import__('os').environ.get('UAVDT_ROOT', 'data/UAVDT_EXTERNAL_GENERALIZATION'))
assert root.is_dir(),'original ROOT not mounted'
assert not (p/'replay_started.json').exists(),'ONE REPLAY ALREADY STARTED'
gate=json.loads((p/'view_gate.json').read_text());assert gate['status']=='PASS'
c=json.loads((d/'UAVDT_CACHE_CHECK.json').read_text());assert c['status']=='CACHE COMPLETENESS PASS' and c['visual_cues_complete']
assert all(v['sequences']==20 and v['frames']==16592 for v in c['detectors'].values())
l=json.loads((d/'LOCK_BEFORE.json').read_text());assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in l['actual'].items())
src=pathlib.Path(__import__('os').environ.get('V7_UAVDT_RESULT', 'results/V7_UAVDT_RESULT.json'));ref=json.loads(src.read_text())
assert hashlib.sha256((r/'acmot_v7.py').read_bytes()).hexdigest()==ref['frozen_policy']['acmot_v7_sha256']
assert hashlib.sha256((r/'tools/v7/systems.py').read_bytes()).hexdigest()==ref['frozen_policy']['systems_py_sha256']
# Verify cached data hashes again; local only. No detector inference or images.
for det,v in c['detectors'].items():
 for row in v['rows']:
  f=r/'outputs/det_cache_uavdt_native'/det/(row['sequence']+'.npz')
  assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256'],str(f)
view=p/'local_view';assert not view.exists()
for sub in ['annotations','ignore','sequences']:(view/sub).mkdir(parents=True)
old=r/'outputs/uavdt_view'
for row in gate['rows']:
 s=row['seq'];shutil.copy2(old/'annotations'/f'{s}.txt',view/'annotations'/f'{s}.txt');ig=old/'ignore'/f'{s}.txt'
 if ig.exists():shutil.copy2(ig,view/'ignore'/f'{s}.txt')
 f=view/'sequences'/s;f.mkdir()
 for i in range(1,row['frames']+1):(f/f'img{i:06}.jpg').touch()
shutil.copy2(old/'task.json',view/'task.json')
os.environ['V7_SPLIT']='uavdt';os.environ['V7_DETS']='yolov8,rtdetr';os.environ['ACMOT_UAVDT_VIEW']=str(view);os.environ['V7_WORKERS']='1'
sys.path.insert(0,os.environ['ACMOT_TRACKEVAL'])
from tools.v7 import dev,bootstrap
from tools.seqstats import combine,HOTA
import motmetrics
assert len(dev.split_sequences('uavdt'))==20
dev.out_dir=lambda split:p/'runs'/split
jobs=[]
def progress():
 (p/'replay_progress.json').write_text(json.dumps({'jobs':jobs,'elapsed_seconds':time.monotonic()-t},indent=2)+'\n')
class Serial:
 def __init__(self,*a,**kw):pass
 def __enter__(self):return self
 def __exit__(self,*a):pass
 def map(self,f,items,chunksize=1):
  for job in items:
   st=time.monotonic();q={'job':list(job),'status':'STARTED'};jobs.append(q);progress()
   try:f(job);q['status']='DONE'
   except BaseException as ex:q['status']='ERROR';q['error']=repr(ex);raise
   finally:q['seconds']=time.monotonic()-st;progress();print(q,flush=True)
   yield None
dev.ProcessPoolExecutor=Serial
res={'status':'BLOCKED','historical_command':'V7_SPLIT=uavdt V7_DETS=yolov8,rtdetr ACMOT_UAVDT_VIEW=<view> python tools/v7/dev.py run NATIVE V7f; dev.py report NATIVE V7f; tools/v7/bootstrap.py NATIVE V7f --protocol internal','reference_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'runtime_only':'Sequential executor, revision output directory, verified annotation/ignore copy and local zero-byte frame placeholders as preregistered. No image reads. Original source ROOT is mounted.','motion_cue':'E56 dev.track_sequence calls CachedDetector.visual_dict and passes vis.get("motion") to layer.step; complete local visual_cues available.'}
(p/'replay_started.json').write_text(json.dumps(res,indent=2)+'\n')
try:
 dev.run('uavdt',['NATIVE','V7f'],['yolov8','rtdetr'],workers=1);dev.report('uavdt',['NATIVE','V7f'],['yolov8','rtdetr'])
 orig=ref['bootstrap'];diff=[];points={}
 for det in ['yolov8','rtdetr']:
  points[det]={}
  for sy,arm in [('NATIVE','A'),('V7f','B')]:
   m=combine(bootstrap.cells('uavdt',sy,[det],'internal'));points[det][sy]=m
   for k,v in orig['per_det'][det].items():
    if float(m[k])!=v[arm]:diff.append({'scope':det,'metric':k,'arm':arm,'expected':v[arm],'obtained':m[k]})
 res['points']=points;res['point_differences']=diff
 if diff:res['status']='FAIL — all replay results rejected (point mismatch)'
 else:
  boot=bootstrap.run('uavdt','NATIVE','V7f',['yolov8','rtdetr'],'internal',10000,42)
  def walk(a,b,path):
   for k,v in a.items():
    if isinstance(v,dict):walk(v,b[k],path+[k])
    elif v!=b[k]:diff.append({'path':path+[k],'expected':v,'obtained':b[k]})
  walk(orig,boot,[]);res['bootstrap']=boot;res['differences']=diff
  if diff:res['status']='FAIL — all replay results rejected (bootstrap mismatch)'
  else:
   def ext(cells):
    m=combine(cells)
    with contextlib.redirect_stdout(io.StringIO()):h=HOTA().combine_sequences({str(i):s['hota'] for i,s in enumerate(cells)})
    return dict(m,DetA=100*float(np.mean(h['DetA'])),AssA=100*float(np.mean(h['AssA'])))
   res['accepted']={det:{sy:ext(bootstrap.cells('uavdt',sy,[det],'internal')) for sy in ['NATIVE','V7f']} for det in ['yolov8','rtdetr']}
   for det in res['accepted']:res['accepted'][det]['paired']=bootstrap.paired(bootstrap.cells('uavdt','NATIVE',[det],'internal'),bootstrap.cells('uavdt','V7f',[det],'internal'),ext,10000,42,['DetA','AssA'])
   res['status']='PASS — all historical fields exactly equal'
except BaseException as ex:res['error']=repr(ex);res['traceback']=traceback.format_exc();res['status']='BLOCKED — replay attempted; no retry'
finally:
 res['seconds']=time.monotonic()-t;res['lock_after']=all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in l['actual'].items());(p/'E56_REPLAY_GATE.json').write_text(json.dumps(res,indent=2)+'\n');print(res['status'],res.get('point_differences'),res.get('error'),flush=True)
