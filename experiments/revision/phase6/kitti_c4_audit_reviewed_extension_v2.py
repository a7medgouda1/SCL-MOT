import os,sys,pathlib,json,collections,time,pickle,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from kitti_common import *
from scipy.optimize import linear_sum_assignment
from acmot_v7 import V7Layer,logit,iou_matrix
import acmot_v7
t=time.monotonic();lockcheck();dev,ke=setup()
from tools.run_policy_validation import CachedDetector
assert json.loads((p/'C3_gate.json').read_text())['status'] in ('NEW BASELINE','PASS')
plan=json.loads((p/'kitti_c4_plan.json').read_text());rows=[];rescues=[];fn=p/'C4_group_precision.json';fr=p/'C4_rescue.json'
if fn.exists():rows=json.loads(fn.read_text())['conditions']
if fr.exists():rescues=json.loads(fr.read_text())['conditions']
def save(file,conditions):
 write(file,{'designation':'new analyses; BoT-SORT only is new baseline','protocol':plan,'diagnostic_matching':'maximum cardinality then IoU; class-aware IoU>=0.5, labels evaluation only','conditions':conditions,'wall_seconds':time.monotonic()-t,'lock':lockcheck()})
def gt_for(s):
 g=collections.defaultdict(list)
 for line in (w/'gt/label_02'/f'{s}.txt').read_text().splitlines():
  z=line.split()
  if len(z)<10 or int(z[1])<0 or z[2].lower() not in ('car','pedestrian') or float(z[3])>0 or int(z[4])>2:continue
  g[int(z[0])+1].append((2 if z[2].lower()=='car' else 0,[float(x) for x in z[6:10]]))
 return g
def hits(boxes,classes,g):
 boxes=np.asarray(boxes).reshape(-1,4);classes=np.asarray(classes);out=set()
 for c in (0,2):
  idx=np.flatnonzero(classes==c);gbox=np.asarray([x[1] for x in g if x[0]==c]).reshape(-1,4)
  if len(idx) and len(gbox):
   M=iou_matrix(boxes[idx],gbox);reward=min(M.shape)+1.;i,j=linear_sum_assignment(-np.where(M>=.5,reward+M,0));out.update(map(int,idx[i[M[i,j]>=.5]]))
 return out
def groupstats(cd,audit,g):
 n=np.zeros(3,int);tp=np.zeros(3,int);modes=collections.Counter();cold=0
 assert len(audit)==cd.frames
 for i,a in enumerate(audit,1):
  cd.frame=i;raw=cd.detect(None,0.,None,736);modes[a['regime']]+=1
  if 't1' not in a:cold+=1;continue
  labels=np.where(logit([q.confidence for q in raw])<a['t1'],0,np.where(logit([q.confidence for q in raw])<a['t2'],1,2))
  h=hits([[q.x1,q.y1,q.x2,q.y2] for q in raw],[q.class_id for q in raw],g[i])
  n+=np.bincount(labels,minlength=3);tp+=np.bincount(labels[list(h)],minlength=3)
 return {'counts':n.tolist(),'matched':tp.tolist(),'mode_frames':dict(modes),'cold_frames_excluded':cold}
for det in ('yolov8','rtdetr'):
 for host,suf in [('bytetrack',''),('ocsort','@trk:ocsort'),('botsort','@trk:botsort')]:
  for tf in ('identity','scale05','pow3'):
   system='V7f'+('' if tf=='identity' else '@t:'+tf)+suf
   subset(ke,host);seqs=ke.seqs()
   name=f'{det}/{host}/{tf}'
   if any(x['name']==name and x['status']=='PASS' for x in rows):continue
   row={'name':name,'detector':det,'host':host,'transform':tf,'status':'RUNNING','designation':'new baseline (second environment)' if host=='botsort' else 'new analysis','per_sequence':{}};rows.append(row);save(fn.name,rows)
   for s in seqs:
    dev.track_one(('kitti',system,det,s))
    f=p/'outputs/v7/kitti'/system/det/(s+'.trk.pkl');a=pickle.load(f.open('rb'))
    cd=CachedDetector(str(pathlib.Path(dev.SPLITS['kitti']['native'])/det/(s+'.npz')),transform=None if tf=='identity' else tf)
    row['per_sequence'][s]=groupstats(cd,a['audit'],gt_for(s));save(fn.name,rows)
   n=np.sum([x['counts'] for x in row['per_sequence'].values()],axis=0);tp=np.sum([x['matched'] for x in row['per_sequence'].values()],axis=0)
   row['groups']={g:{'candidates':int(n[i]),'matched':int(tp[i]),'precision':float(tp[i]/n[i]) if n[i] else None} for i,g in enumerate(('background','uncertain','confident'))}
   row['mode_frames']=dict(sum((collections.Counter(x['mode_frames']) for x in row['per_sequence'].values()),collections.Counter()));row['cold_frames_excluded_from_precision']=sum(x['cold_frames_excluded'] for x in row['per_sequence'].values());row['status']='PASS';save(fn.name,rows);print('GROUP',name,row['groups'],flush=True)
orig=acmot_v7.V7Layer;oldhost=dev._ocsort_host
for det in ('yolov8','rtdetr'):
 for tf in ('identity',):
  system='V7f'+('' if tf=='identity' else '@t:'+tf)+'@trk:ocsort';subset(ke,'ocsort')
  name=f'{det}/{tf}'
  if any(x['name']==name and x['status']=='PASS' for x in rescues):continue
  ref=ke.evaluate(det,system);row={'name':name,'detector':det,'host':'ocsort','transform':tf,'status':'RUNNING','designation':'new analysis','per_sequence':{}};rescues.append(row);save(fr.name,rescues)
  root=p/'outputs/v7/kitti_trackeval'/det;tname=system.replace('@','__')
  config=ke.trackeval.datasets.Kitti2DBox.get_default_dataset_config();config.update(GT_FOLDER=str(ke.GT),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=[tname],CLASSES_TO_EVAL=ke.CLASSES,SPLIT_TO_EVAL='training',PRINT_CONFIG=False)
  ds=ke.trackeval.datasets.Kitti2DBox(config)
  for si,s in enumerate(ke.seqs()):
   counts=collections.Counter();births={};confirmed=set();state={};g=gt_for(s)
   class TraceLayer(orig):
    def step(self,boxes,scores,motion=None,classes=None):
     state.clear();state['frame']=self.frame+1;state['raw']=np.asarray(boxes).reshape(-1,4);state['classes']=np.asarray(classes);state['rescue']=set()
     def trace(f,event,arg):
      if event=='call':return trace if f.f_code is orig.step.__code__ else None
      if event=='return' and arg is not None and arg.log['n_rescued']:
       state['rescue']=set(map(int,f.f_locals['idx']));assert len(state['rescue'])==arg.log['n_rescued']
      return trace
     sys.settrace(trace)
     try:dec=super().step(boxes,scores,motion,classes)
     finally:sys.settrace(None)
     state['keep']=np.asarray(dec.keep);state['hits']=hits(state['raw'],state['classes'],g[state['frame']]) if state['rescue'] else set()
     counts['rescued']+=len(state['rescue']);counts['rescued_gt_match']+=len(state['rescue']&state['hits'])
     return dec
   def host(h):
    tr=oldhost(h);old=tr.update
    def update(dets,shape,assoc):
     high=[];unmatched=[];born={};resc=state['rescue'];passed=state['keep']
     def trace(f,event,arg):
      if event=='call':return trace if f.f_code is tr.t.update.__func__.__code__ else None
      if event=='line' and f.f_lineno==308:
       high[:]=np.flatnonzero(f.f_locals['remain_inds']).tolist();unmatched[:]=f.f_locals['unmatched_dets'].tolist()
      if event=='line' and f.f_lineno==310:
       idx=int(passed[high[int(f.f_locals['i'])]]);tid=int(f.f_locals['trk'].id)+1
       if idx in resc:born[idx]=tid
      return trace
     if resc:sys.settrace(trace)
     try:out=old(dets,shape,assoc)
     finally:sys.settrace(None)
     if resc:
      admitted={int(passed[i]) for i in high};new={int(passed[high[i]]) for i in unmatched}
      assert set(born)==resc&new
      counts['assigned_existing']+=len(resc&(admitted-new));counts['not_admitted']+=len(resc-admitted)
      counts['started_track']+=len(born);counts['started_track_gt_match']+=len(set(born)&state['hits'])
      for i,tid in born.items():assert tid not in births;births[tid]={'frame':state['frame'],'gt_match':i in state['hits']}
     for trk in tr.t.trackers:
      tid=int(trk.id)+1
      if tid in births and trk.hit_streak>=tr.t.min_hits:confirmed.add(tid)
     return out
    tr.update=update;return tr
   acmot_v7.V7Layer=TraceLayer;dev._ocsort_host=host
   try:lines,audit,n=dev.track_sequence('kitti',system,det,s)
   finally:acmot_v7.V7Layer=orig;dev._ocsort_host=oldhost
   old=pickle.load((p/'outputs/v7/kitti'/system/det/(s+'.trk.pkl')).open('rb'));assert ''.join(lines)==old['tracks_txt']
   assert counts['rescued']==sum(a['n_rescued'] for a in old['audit'])
   reported=collections.Counter(int(a.split(',')[1]) for a in lines if int(a.split(',')[1]) in births)
   counts['confirmed']=len(confirmed);counts['reported']=len(reported);counts['confirmed_and_reported']=len(confirmed&reported.keys());counts['output_rows']=sum(reported.values())
   raw=ds.get_raw_seq_data(tname,s)
   for c in ke.CLASSES:
    original_ids=[]
    def trace(f,event,arg):
     if event=='call':return trace if f.f_code.co_name=='get_preprocessed_seq_data' and f.f_code.co_filename.endswith('kitti_2d_box.py') else None
     if event=='return' and 'unique_tracker_ids' in f.f_locals:original_ids.extend(map(int,f.f_locals['unique_tracker_ids']))
     return trace
    sys.settrace(trace)
    try:data=ds.get_preprocessed_seq_data(raw,c)
    finally:sys.settrace(None)
    assert len(original_ids)==data['num_tracker_ids']
    prev=np.full(data['num_gt_ids'],np.nan);fp=0;subfp=0;subrows=0
    for i,(gids,tids) in enumerate(zip(data['gt_ids'],data['tracker_ids'])):
     mask=np.array([original_ids[int(j)] in births for j in tids],bool);subrows+=int(mask.sum())
     if not len(gids):fp+=len(tids);subfp+=int(mask.sum());continue
     if not len(tids):continue
     sim=data['similarity_scores'][i];score=1000*(tids[np.newaxis,:]==prev[gids[:,np.newaxis]])+sim;score[sim<.5-np.finfo(float).eps]=0
     mr,mc=linear_sum_assignment(-score);valid=score[mr,mc]>np.finfo(float).eps;mr,mc=mr[valid],mc[valid]
     prev[:]=np.nan;prev[gids[mr]]=tids[mc];fp+=len(tids)-len(mc);subfp+=int(mask.sum()-mask[mc].sum())
    assert fp==ref[si][c]['CLEAR']['CLR_FP'],(s,c,fp,ref[si][c]['CLEAR']['CLR_FP'])
    counts['eval_eligible_rows']+=subrows;counts['fp_rows']+=subfp;counts['all_fp_rows']+=fp
   counts['ignored_rows']=counts['output_rows']-counts['eval_eligible_rows'];row['per_sequence'][s]=dict(counts);save(fr.name,rescues)
  total=collections.Counter()
  for x in row['per_sequence'].values():total.update(x)
  row['counts']=dict(total);row['fp_share_percent']=100*total['fp_rows']/max(1,total['all_fp_rows']);row['rescued_gt_match_percent']=100*total['rescued_gt_match']/max(1,total['rescued']);row['exact_track_bytes']=True;row['exact_clear_fp']=True;row['status']='PASS';save(fr.name,rescues);print('RESCUE',name,row['counts'],flush=True)
print('C4 AUDIT COMPLETE',len(rows),len(rescues),'LOCK',lockcheck()['count'],flush=True)
