import pathlib,os,sys,json,time,collections,numpy as np,importlib.util,hashlib,contextlib,io
from scipy.optimize import linear_sum_assignment
from acmot_v7 import V7Layer,iou_matrix
from tools.v7.mot17_eval_v7 import load_mot17_eval
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase1';e=pathlib.Path(os.environ['ACMOT_EXT'])
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items())
spec=importlib.util.spec_from_file_location('motrunner',r/'tools/v7/external/mot17_bytetrack_v7.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text());ims=ann['images'];gt=collections.defaultdict(list)
for a in ann['annotations']:
 if a['category_id']==1 and a.get('conf',1)>0:
  x,y,w,h=a['bbox'];gt[a['image_id']].append([x,y,x+w,y+h])
oldstep=V7Layer.step;oldupdate=m.OCSortHost.update;state={};records=[];births=collections.defaultdict(dict);confirmed=collections.defaultdict(set)
def step(self,*args,**kw):
 state.clear();state['raw']=np.asarray(args[0]);state['rescue']=set()
 def trace(f,event,arg):
  if event=='call':return trace if f.f_code is oldstep.__code__ else None
  if event=='return' and f.f_code is oldstep.__code__ and arg.log['n_rescued']:
   state['rescue']=set(map(int,f.f_locals['idx']));assert len(state['rescue'])==arg.log['n_rescued']
  return trace
 sys.settrace(trace)
 try:dec=oldstep(self,*args,**kw)
 finally:sys.settrace(None)
 state['keep']=np.asarray(dec.keep);return dec
def update(self,dets,shape,assoc):
 im=ims[len(records)];s=im['file_name'].split('/')[0];fid=im['frame_id'];passed=state['keep'];rescue=state['rescue'];high=[];unmatched=[];born={}
 def trace(f,event,arg):
  if event=='call':return trace if f.f_code is self.t.update.__func__.__code__ else None
  if event=='line' and f.f_lineno==308:
   high[:]=np.flatnonzero(f.f_locals['remain_inds']).tolist();unmatched[:]=f.f_locals['unmatched_dets'].tolist()
  if event=='line' and f.f_lineno==310:
   idx=int(passed[high[int(f.f_locals['i'])]]);tid=int(f.f_locals['trk'].id)+1
   if idx in rescue:born[idx]=tid
  return trace
 if rescue:sys.settrace(trace)
 try:out=oldupdate(self,dets,shape,assoc)
 finally:sys.settrace(None)
 for idx,tid in born.items():
  assert tid not in births[s];births[s][tid]={'birth_frame':fid,'raw_index':idx}
 for tr in self.t.trackers:
  tid=int(tr.id)+1
  if tid in births[s] and tr.hit_streak>=self.t.min_hits:confirmed[s].add(tid)
 hits=set()
 if rescue:
  g=np.asarray(gt[im['id']]).reshape(-1,4);boxes=state['raw']
  if len(g) and len(boxes):
   mat=iou_matrix(boxes,g);i,j=linear_sum_assignment(-np.where(mat>=.5,1+mat,0));hits=set(map(int,i[mat[i,j]>=.5]))
  admitted=set(int(passed[i]) for i in high);new=set(int(passed[high[i]]) for i in unmatched);assert set(born)==rescue&new
 else:admitted=set();new=set()
 for idx,tid in born.items():births[s][tid]['gt_match_at_birth']=idx in hits
 records.append({'seq':s,'frame':fid,'rescued':len(rescue),'rescued_gt_match':len(rescue&hits),'assigned_existing':len(rescue&(admitted-new)),'started_track':len(born),'started_track_gt_match':len(set(born)&hits),'not_admitted':len(rescue-admitted)})
 return out
V7Layer.step=step;m.OCSortHost.update=update
me=load_mot17_eval();te=me.trackeval;results=[];start=time.monotonic();root=p/'B6_followup_restart_runs'
def save():
 (p/'B6_followup_restart.json').write_text(json.dumps({'method':'Trace frozen rescue raw indices and native OC-SORT birth IDs, hit_streak >= min_hits=3. GT match: Hungarian all raw boxes vs valid pedestrian GT, IoU>=.5, maximize match count then IoU. Reported output rows counted from exact MOT writer; FP uses the official TrackEval distractor preprocessing and CLEAR matching at .5, with total FP exactly checked. Preprocessing-removed rows are counted separately.','conditions':results,'wall_seconds':time.monotonic()-start},indent=2)+'\n')
for stream in ['st','bt']:
 for tf in ([None,'scale05','pow3','temp2','temp05'] if stream=='st' else [None]):
  t=time.monotonic();records.clear();births.clear();confirmed.clear();name=f'OC_{stream}_V7f'+('_t_'+tf if tf else '')
  sys.argv=['audit','--system','V7f'+('@t:'+tf if tf else ''),'--stream',stream,'--host','ocsort','--name',name,'--root',str(root)]
  m.main();assert len(records)==len(ims)
  old=p/'runs/MOT17-val'/name;new=root/'MOT17-val'/name
  assert all((old/'data'/x.name).read_bytes()==x.read_bytes() for x in (new/'data').glob('*.txt'))
  logs=json.loads((old/'per_frame.json').read_text())['audit'];assert all(x['rescued']==y['n_rescued'] for x,y in zip(records,logs))
  dc=te.datasets.MotChallenge2DBox.get_default_dataset_config();dc.update(dict(GT_FOLDER=str(me.GT),TRACKERS_FOLDER=str(root),BENCHMARK='MOT17',SPLIT_TO_EVAL='val',TRACKERS_TO_EVAL=[name],TRACKER_SUB_FOLDER='data',PRINT_CONFIG=False,SEQMAP_FILE=str(me.GT/'seqmaps/MOT17-val.txt')))
  ds=te.datasets.MotChallenge2DBox(dc);ref=me.evaluate(p/'runs',name);per={}
  for s in me.SEQS:
   row={k:sum(x[k] for x in records if x['seq']==s) for k in ('rescued','rescued_gt_match','assigned_existing','started_track','started_track_gt_match','not_admitted')}
   ids=set(births[s]);reported=collections.Counter()
   for ln in (new/'data'/f'{s}.txt').read_text().splitlines():
    tid=int(ln.split(',')[1])
    if tid in ids:reported[tid]+=1
   row.update(confirmed=len(confirmed[s]),reported=len(reported),confirmed_and_reported=len(confirmed[s]&reported.keys()),output_rows=sum(reported.values()))
   raw=ds.get_raw_seq_data(name,s);original_ids=[]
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
    born_cols=np.array([original_ids[int(j)] in ids for j in tids],bool);subrows+=int(born_cols.sum())
    if not len(gids):fp+=len(tids);subfp+=int(born_cols.sum());continue
    if not len(tids):continue
    sim=data['similarity_scores'][i];score=1000*(tids[np.newaxis,:]==prev[gids[:,np.newaxis]])+sim
    score[sim<.5-np.finfo(float).eps]=0
    mr,mc=linear_sum_assignment(-score);valid=score[mr,mc]>np.finfo(float).eps;mr,mc=mr[valid],mc[valid]
    prev[:]=np.nan;prev[gids[mr]]=tids[mc];fp+=len(tids)-len(mc);subfp+=int(born_cols.sum()-born_cols[mc].sum())
   assert fp==ref[s]['CLEAR']['CLR_FP'],(s,fp,ref[s]['CLEAR']['CLR_FP'])
   row.update(eval_eligible_rows=subrows,ignored_rows=row['output_rows']-subrows,fp_rows=subfp,all_fp_rows=int(fp));per[s]=row
  total={k:sum(x[k] for x in per.values()) for k in next(iter(per.values()))};total['fp_share_percent']=100*total['fp_rows']/max(1,total['all_fp_rows']);total['rescued_gt_match_percent']=100*total['rescued_gt_match']/max(1,total['rescued'])
  results.append({'name':name,'counts':total,'per_sequence':per,'exact_track_bytes':True,'seconds':time.monotonic()-t});save();print(name,total,flush=True)
assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());print('B6 FOLLOWUP COMPLETE',time.monotonic()-start,'LOCK',len(lock),flush=True)
