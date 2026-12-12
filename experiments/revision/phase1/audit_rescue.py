import pathlib,os,sys,json,time,collections,numpy as np,importlib.util,hashlib
from scipy.optimize import linear_sum_assignment
from acmot_v7 import V7Layer,iou_matrix
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase1';e=pathlib.Path(os.environ['ACMOT_EXT'])
spec=importlib.util.spec_from_file_location('motrunner',r/'tools/v7/external/mot17_bytetrack_v7.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text());ims=ann['images'];gt=collections.defaultdict(list)
for a in ann['annotations']:
 if a['category_id']==1 and a.get('conf',1)>0:
  x,y,w,h=a['bbox'];gt[a['image_id']].append([x,y,x+w,y+h])
oldstep=V7Layer.step; oldupdate=m.OCSortHost.update
state={}; records=[]
def step(self,*args,**kw):
 state.clear(); state['raw']=np.asarray(args[0]); state['rescue']=set()
 def trace(f,event,arg):
  if event=='call':return trace if f.f_code is oldstep.__code__ else None
  if event=='return' and f.f_code is oldstep.__code__:
   if arg.log['n_rescued']:
    ids=f.f_locals['idx'];state['rescue']=set(map(int,ids));assert len(ids)==arg.log['n_rescued']
  return trace
 sys.settrace(trace)
 try:dec=oldstep(self,*args,**kw)
 finally:sys.settrace(None)
 state['keep']=np.asarray(dec.keep);state['count']=dec.log['n_rescued'];return dec
def update(self,dets,shape,assoc):
 passed=state['keep']; rescue=state['rescue']; high=[];unmatched=[]
 def trace(f,event,arg):
  if event=='call':return trace if f.f_code is self.t.update.__func__.__code__ else None
  if event=='line' and f.f_lineno==308:
   high[:]=np.flatnonzero(f.f_locals['remain_inds']).tolist();unmatched[:]=f.f_locals['unmatched_dets'].tolist()
  return trace
 if rescue:sys.settrace(trace)
 try:out=oldupdate(self,dets,shape,assoc)
 finally:sys.settrace(None)
 if rescue:
  # native OC-SORT: high detections not unmatched after both association rounds updated a prior track
  assert len(high)>0 and len(unmatched)<=len(high)
  admitted=set(int(passed[i]) for i in high);born=set(int(passed[high[i]]) for i in unmatched)
  assigned=rescue & (admitted-born);birth=rescue & born
  im=ims[len(records)];g=np.asarray(gt[im['id']]).reshape(-1,4);boxes=state['raw'];hits=set()
  if len(g) and len(boxes):
   mat=iou_matrix(boxes,g);i,j=linear_sum_assignment(-np.where(mat>=.5,1+mat,0));hits=set(map(int,i[mat[i,j]>=.5]))
  records.append({'seq':im['file_name'].split('/')[0],'frame':im['frame_id'],'rescued':len(rescue),'assigned_existing':len(assigned),'started_track':len(birth),'started_track_gt_match':len(birth & hits),'not_admitted':len(rescue-admitted)})
 else:
  im=ims[len(records)];records.append({'seq':im['file_name'].split('/')[0],'frame':im['frame_id'],'rescued':0,'assigned_existing':0,'started_track':0,'started_track_gt_match':0,'not_admitted':0})
 return out
V7Layer.step=step;m.OCSortHost.update=update
results=[];start=time.monotonic();keys=['rescued','assigned_existing','started_track','started_track_gt_match','not_admitted']
for stream in ['st','bt']:
 for tf in ([None,'scale05','pow3','temp2','temp05'] if stream=='st' else [None]):
  t=time.monotonic();records.clear();name=f'OC_{stream}_V7f'+('_t_'+tf if tf else '')
  sys.argv=['audit','--system','V7f'+('@t:'+tf if tf else ''),'--stream',stream,'--host','ocsort','--name',name,'--root',str(p/'rescue_runs')]
  m.main();assert len(records)==len(ims)
  old=p/'runs/MOT17-val'/name;new=p/'rescue_runs/MOT17-val'/name
  match=all((old/'data'/x.name).read_bytes()==x.read_bytes() for x in (new/'data').glob('*.txt'));assert match
  logs=json.loads((old/'per_frame.json').read_text())['audit'];assert all(x['rescued']==y['n_rescued'] for x,y in zip(records,logs))
  total={k:sum(x[k] for x in records) for k in keys};assert total['rescued']==total['assigned_existing']+total['started_track']+total['not_admitted']
  per={s:{k:sum(x[k] for x in records if x['seq']==s) for k in keys} for s in sorted(set(x['seq'] for x in records))}
  results.append(dict(name=name,counts=total,per_sequence=per,exact_track_bytes=match,seconds=time.monotonic()-t))
  (p/'B6_rescue_audit.json').write_text(json.dumps({'method':'Trace native OC-SORT association and new track creation without changing frozen code; one-to-one frame-level Hungarian GT matching over raw candidates at IoU>=0.5; a birth is internal initialization, not necessarily confirmed output. All tracks byte-identical to reproduced references. PD-SORT skipped (missing pinned replay inputs).','conditions':results,'wall_seconds':time.monotonic()-start},indent=2)+'\n')
  print(name,total,'exact',match,flush=True)
