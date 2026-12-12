import os,sys,pathlib,json,hashlib,runpy,collections,pickle
import numpy as np
from scipy.optimize import linear_sum_assignment
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase8_pdsort';e=pathlib.Path(os.environ['ACMOT_EXT'])
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual']
def check():
 assert len(lock)==12 and all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());return '12/12'
check()
assert all(x['status']=='PASS' for x in json.loads((p/'PD_REPLAY_GATE_V2.json').read_text()).values())
manifest=json.loads((p/'RESTORE_MANIFEST.json').read_text());assert all(hashlib.sha256((e/'PD_SORT'/n).read_bytes()).hexdigest()==h for n,h in manifest['files'].items())
sys.path.insert(0,str(r));sys.path.insert(0,os.environ['ACMOT_TRACKEVAL']);sys.path.insert(0,str(e/'PD_SORT'))
from tools.v7.mot17_eval_v7 import load_mot17_eval
me=load_mot17_eval()
import acmot_v7
from acmot_v7 import iou_matrix
from trackers.ocsort_tracker import ocsort as oc
orig=acmot_v7.V7Layer; old=oc.OCSort
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text())
by={(x['file_name'].split('/')[0],int(x['frame_id'])):x['id'] for x in ann['images']}
gt=collections.defaultdict(list)
for a in ann['annotations']:
 if a['category_id']==1 and a.get('conf',1)>0:
  x,y,w,h=a['bbox'];gt[a['image_id']].append([x,y,x+w,y+h])
state={};totals=collections.defaultdict(collections.Counter);births=collections.defaultdict(dict);confirmed=collections.defaultdict(set)
class TraceLayer(orig):
 def step(self,boxes,scores,motion=None,classes=None):
  state.clear();state['raw']=np.asarray(boxes).reshape(-1,4);state['rescue']=set()
  def trace(f,event,arg):
   if event=='call':return trace if f.f_code is orig.step.__code__ else None
   if event=='return' and arg is not None and arg.log['n_rescued']:
    state['rescue']=set(map(int,f.f_locals['idx']));assert len(state['rescue'])==arg.log['n_rescued']
   return trace
  sys.settrace(trace)
  try:dec=super().step(boxes,scores,motion,classes)
  finally:sys.settrace(None)
  state['keep']=np.asarray(dec.keep);return dec
class TraceHost(old):
 def update(self,dets,*args,**kw):
  tag=args[-1];seq,frame=tag.split(':');frame=int(frame);resc=state['rescue'];passed=state['keep'];cnt=totals[seq]
  assert not self.use_byte
  high=[];unmatched=[];born={}
  def trace(f,event,arg):
   if event=='call':return trace if f.f_code is old.update.__code__ else None
   if event=='line' and f.f_lineno==436:
    high[:]=np.flatnonzero(f.f_locals['remain_inds']).tolist();unmatched[:]=list(f.f_locals['unmatched_dets'])
   if event=='line' and f.f_lineno==438:
    idx=int(passed[high[int(f.f_locals['i'])]]);tid=int(f.f_locals['trk'].id)+1
    if idx in resc:born[idx]=tid
   return trace
  if resc:sys.settrace(trace)
  try:out=super().update(dets,*args,**kw)
  finally:sys.settrace(None)
  if resc:
   admitted={int(passed[i]) for i in high};new={int(passed[high[i]]) for i in unmatched};assert set(born)==resc&new
   b=state['raw'];g=np.asarray(gt[by[(seq,frame)]]).reshape(-1,4);hits=set()
   if len(b) and len(g):
    M=iou_matrix(b,g);i,j=linear_sum_assignment(-np.where(M>=.5,min(M.shape)+1+M,0));hits=set(map(int,i[M[i,j]>=.5]))
   cnt.update({'rescued':len(resc),'assigned_existing':len(resc&(admitted-new)),'not_admitted':len(resc-admitted),'started_track':len(born),'rescued_gt_match':len(resc&hits),'started_track_gt_match':len(set(born)&hits)})
   for i,tid in born.items():assert tid not in births[seq];births[seq][tid]={'frame':frame,'gt_match':i in hits}
  for trk in self.tracklets:
   tid=int(trk.id)+1
   if tid in births[seq] and trk.hit_streak>=self.min_hits:confirmed[seq].add(tid)
  return out
acmot_v7.V7Layer=TraceLayer;oc.OCSort=TraceHost
out=p/'audit_replay_v2';sys.argv=['pdsort_v7.py','--system','V7f','--name','PD_V7f_trace','--root',str(out)]
try:runpy.run_path(str(r/'tools/v7/external/pdsort_v7.py'),run_name='__main__')
finally:acmot_v7.V7Layer=orig;oc.OCSort=old
(p/'PD_TRACE_COUNTS_V2.json').write_text(json.dumps({'totals':{k:dict(v) for k,v in totals.items()},'births':births,'confirmed':{k:sorted(v) for k,v in confirmed.items()}},indent=2))
refroot=p/'replay_v2';refname='PD_V7f';trace_name='PD_V7f_trace';ref=me.evaluate(refroot,refname)
refdata=refroot/'MOT17-val'/refname/'data';newdata=out/'MOT17-val'/trace_name/'data'
assert set(x.name for x in refdata.glob('*.txt'))==set(x.name for x in newdata.glob('*.txt'))
assert all((refdata/x.name).read_bytes()==x.read_bytes() for x in newdata.glob('*.txt'))
audit=json.loads((refdata.parent/'audit.json').read_text());assert sum(x['n_rescued'] for x in audit)==sum(x['rescued'] for x in totals.values())
dc=me.trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
dc.update(dict(GT_FOLDER=str(me.GT),TRACKERS_FOLDER=str(refroot),BENCHMARK='MOT17',SPLIT_TO_EVAL='val',TRACKERS_TO_EVAL=[refname],TRACKER_SUB_FOLDER='data',PRINT_CONFIG=False,SEQMAP_FILE=str(me.GT/'seqmaps/MOT17-val.txt')))
ds=me.trackeval.datasets.MotChallenge2DBox(dc)
rows={}
for seq in me.SEQS:
 cnt=totals[seq];ids=births[seq];assert cnt['rescued']==cnt['assigned_existing']+cnt['started_track']+cnt['not_admitted']
 reported=collections.Counter(int(float(a.split(',')[1])) for a in (newdata/f'{seq}.txt').read_text().splitlines() if int(float(a.split(',')[1])) in ids)
 cnt.update({'confirmed':len(confirmed[seq]),'reported':len(reported),'confirmed_and_reported':len(confirmed[seq]&reported.keys()),'output_rows':sum(reported.values())})
 raw=ds.get_raw_seq_data(refname,seq);original_ids=[]
 def trace(f,event,arg):
  if event=='call':return trace if f.f_code.co_name=='get_preprocessed_seq_data' and f.f_code.co_filename.endswith('mot_challenge_2d_box.py') else None
  if event=='return' and 'unique_tracker_ids' in f.f_locals:original_ids.extend(map(int,f.f_locals['unique_tracker_ids']))
  return trace
 sys.settrace(trace)
 try:data=ds.get_preprocessed_seq_data(raw,'pedestrian')
 finally:sys.settrace(None)
 assert len(original_ids)==data['num_tracker_ids']
 prev=np.full(data['num_gt_ids'],np.nan);fp=0;subfp=0;subrows=0
 for i,(gids,tids) in enumerate(zip(data['gt_ids'],data['tracker_ids'])):
  mask=np.array([original_ids[int(j)] in ids for j in tids],bool);subrows+=int(mask.sum())
  if not len(gids):fp+=len(tids);subfp+=int(mask.sum());continue
  if not len(tids):continue
  sim=data['similarity_scores'][i];score=1000*(tids[np.newaxis,:]==prev[gids[:,np.newaxis]])+sim;score[sim<.5-np.finfo(float).eps]=0
  mr,mc=linear_sum_assignment(-score);valid=score[mr,mc]>np.finfo(float).eps;mr,mc=mr[valid],mc[valid]
  prev[:]=np.nan;prev[gids[mr]]=tids[mc];fp+=len(tids)-len(mc);subfp+=int(mask.sum()-mask[mc].sum())
 assert fp==ref[seq]['CLEAR']['CLR_FP'],(seq,fp,ref[seq]['CLEAR']['CLR_FP'])
 cnt.update({'eval_eligible_rows':subrows,'fp_rows':subfp,'all_fp_rows':fp,'ignored_rows':cnt['output_rows']-subrows})
 rows[seq]=dict(cnt)
 (p/'PD_RESCUE_PROGRESS_V2.json').write_text(json.dumps({'status':'RUNNING','per_sequence':rows,'lock':check()},indent=2))
total=collections.Counter()
for x in rows.values():total.update(x)
assert total['all_fp_rows']==1985
result={'status':'PASS','scope':'PD-SORT original scores, MOT17 val-half, 7 sequences; max-cardinality then IoU >= 0.5 diagnostic matching; GT evaluation only','counts':dict(total),'fp_share_percent':100*total['fp_rows']/max(1,total['all_fp_rows']),'rescued_gt_match_percent':100*total['rescued_gt_match']/max(1,total['rescued']),'per_sequence':rows,'exact_track_bytes':True,'exact_clear_fp':True,'lock':check(),'review':'PENDING independent review'}
with (p/'PD_RESCUE.json').open('x') as f:json.dump(result,f,indent=2)
print('RESCUE COMPLETE',result,flush=True)
