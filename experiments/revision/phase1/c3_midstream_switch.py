import os,sys,pathlib,json,time,collections,hashlib,importlib.util,contextlib,io,numpy as np
from tools.v7.mot17_eval_v7 import load_mot17_eval
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase1';e=pathlib.Path(os.environ['ACMOT_EXT'])
t=time.monotonic();l=json.loads((d/'LOCK_BEFORE.json').read_text());assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in l['actual'].items())
spec=importlib.util.spec_from_file_location('motrunner',r/'tools/v7/external/mot17_bytetrack_v7.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text());original=m.load_stream('st',ann)
seqnames=lambda x:x['file_name'].split('/')[0]
counts=collections.Counter(seqnames(x) for x in ann['images']);shifts={s:n//2+1 for s,n in counts.items()}
me=load_mot17_eval();rows=[];root=p/'C3_runs';protocol='Shift begins at floor(N/2)+1. First half original, remainder score-transformed, boxes/order fixed. First threshold-follow frame: first post-shift clean frame with assoc and birth within 1e-6 of independently reproduced fully transformed replay at corresponding frame; sustained threshold-follow requires 10 consecutive such frames. Record first regime switch after the shift relative to mode immediately preceding shift, not cold start. Fully shifted causal window first available at shift+10. No switch is reported as null, not zero delay.'
def save():
 (p/'C3_switching_delay.json').write_text(json.dumps({'protocol':protocol,'conditions':rows,'wall_seconds':time.monotonic()-t},indent=2)+'\n')
def logs(q):
 return json.loads((q/'per_frame.json').read_text())['audit']
def prefix_lines(path,shift):
 return [line for line in path.read_bytes().splitlines() if int(line.split(b',',1)[0])<shift]
for tf in ['scale05','temp2']:
 modified={}
 for im in ann['images']:
  f=im['file_name'];a=original[f].copy()
  if im['frame_id']>=shifts[seqnames(im)]:a[:,4]=m.TRANSFORMS[tf](np.clip(a[:,4],1e-6,1-1e-6))
  assert np.array_equal(a[:,:4],original[f][:,:4]);modified[f]=a
 m.load_stream=lambda stream,ann:modified
 for host,pre in [('official','BY_official'),('ocsort','OC'),('ultra','BY_ultra')]:
  st=time.monotonic();q={'host':host,'transform':tf,'status':'RUNNING','arms':[]};rows.append(q);save()
  try:
   for arm in ('BASELINE','V7f'):
    at=time.monotonic();name=f'{pre}_st_{arm}_mid_{tf}';sys.argv=['audit','--system',arm,'--stream','st','--host',host,'--name',name,'--root',str(root)]
    m.main();old=p/'runs/MOT17-val'/f'{pre}_st_{arm}';new=root/'MOT17-val'/name
    for s,shift in shifts.items():assert prefix_lines(old/'data'/(s+'.txt'),shift)==prefix_lines(new/'data'/(s+'.txt'),shift),(s,arm,tf)
    with contextlib.redirect_stdout(io.StringIO()):metrics=me.table(root,[name])[name]
    q['arms'].append({'arm':arm,'name':name,'metrics':metrics,'pre_shift_track_prefix_exact':True,'seconds':time.monotonic()-at});save()
   native,scl=q['arms'];dynamic=logs(root/'MOT17-val'/scl['name']);always=logs(p/'runs/MOT17-val'/f'{pre}_st_V7f_t_{tf}');orig=logs(p/'runs/MOT17-val'/f'{pre}_st_V7f')
   assert len(dynamic)==len(always)==len(orig)
   per={}
   for s,shift in shifts.items():
    a=[x for x in dynamic if x['seq']==s];b=[x for x in always if x['seq']==s];c=[x for x in orig if x['seq']==s];n=counts[s]
    assert len(a)==len(b)==len(c)==n
    assert all(x==y for x,y in zip(a[:shift-1],c[:shift-1]))
    def follows(i):
     return a[i]['regime']=='clean' and b[i]['regime']=='clean' and max(abs(a[i][k]-b[i][k]) for k in ('assoc','birth'))<=1e-6
    first=next((i+1 for i in range(shift-1,n) if follows(i)),None)
    sustained=next((i+1 for i in range(shift-1,n-9) if all(follows(j) for j in range(i,i+10))),None)
    before=a[shift-2]['regime'];switch=next((x['frame'] for x in a[shift-1:] if x['regime']!=before),None)
    def seq_metrics(x):
     key=s if s in x['metrics']['per_seq'] else s.replace('-FRCNN','')
     return x['metrics']['per_seq'][key]
    per[s]={'frames':n,'shift_frame':shift,'window_fully_shifted_frame':shift+10,'first_threshold_follow_frame':first,'first_threshold_delay':None if first is None else first-shift,'sustained_10_threshold_follow_frame':sustained,'sustained_delay':None if sustained is None else sustained-shift,'prior_mode':before,'mode_switch_frame':switch,'mode_switch_delay':None if switch is None else switch-shift,'post_shift_mode_counts':dict(collections.Counter(x['regime'] for x in a[shift-1:])),'native_metrics':seq_metrics(native),'scl_metrics':seq_metrics(scl)}
   q['per_sequence']=per;q['status']='PASS';print('C3',host,tf,'HOTA',native['metrics']['pooled']['HOTA'],scl['metrics']['pooled']['HOTA'],'delays',[(s,x['sustained_delay'],x['mode_switch_frame']) for s,x in per.items()],flush=True)
  except Exception as exc:q['status']='BLOCKED';q['error']=repr(exc);print('C3 STOP',q['error'],flush=True)
  finally:q['wall_seconds']=time.monotonic()-st;save()
  if q['status']!='PASS':sys.exit(1)
print('C3 complete',time.monotonic()-t,flush=True)
