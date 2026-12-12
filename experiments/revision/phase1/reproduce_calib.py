import os,sys,time,json,subprocess,pathlib,traceback,contextlib,io,shutil,hashlib
import numpy as np
from tools.v7.mot17_eval_v7 import load_mot17_eval
r=pathlib.Path(os.environ['ACMOT_ROOT']); d=r/'research/final/revision_tvc_2026_12'; p=d/'phase1'; root=p/'runs'; e=pathlib.Path(os.environ['ACMOT_EXT'])
ref=json.loads((r/'research/final/paper2_calib_boot/calib_boot.json').read_text()); dev=json.loads((r/'research/final/V7_DEV_RESULTS.json').read_text())
me=load_mot17_eval(); results=[]; total=time.monotonic(); staging=None
def save():
 (p/'calib_gates.json').write_text(json.dumps({'conditions':results,'elapsed_seconds':time.monotonic()-total},indent=2,default=float)+'\n')
def compare(a,b):return round(float(a),3)==round(float(b),3)
def differences(want,got):
 return {k:{'expected':v,'obtained':got.get(k)} for k,v in want.items() if k not in got or not compare(v,got[k])}
def boot(a,b):
 # Original pooled TrackEval combine, identical ordered random indices; cache repeated ordered draws only.
 A=me.evaluate(root,a);B=me.evaluate(root,b);seq=me.SEQS;keys=['HOTA','MOTA','IDF1','IDS','FP','FN','AssA','DetA']
 rng=np.random.default_rng(42);diffs={k:np.empty(10000) for k in keys}; cache={}
 with contextlib.redirect_stdout(io.StringIO()):
  aa=me.combine([A[s] for s in seq]);bb=me.combine([B[s] for s in seq])
  for i in range(10000):
   idx=tuple(rng.integers(0,len(seq),len(seq)))
   if idx not in cache:
    ra=me.combine([A[seq[j]] for j in idx]);rb=me.combine([B[seq[j]] for j in idx]);cache[idx]=[rb[k]-ra[k] for k in keys]
   for k,v in zip(keys,cache[idx]):diffs[k][i]=v
 return {k:dict(diff=float(bb[k]-aa[k]),ci_lo=float(np.percentile(diffs[k],2.5)),ci_hi=float(np.percentile(diffs[k],97.5)),p_le0=float((diffs[k]<=0).mean()),p_ge0=float((diffs[k]>=0).mean())) for k in keys}
def stage_boost():
 t=time.monotonic(); dst=p/'boost_isolated'; src=e/'BoostTrack'; bt=dst/'BoostTrack'
 # copy tracked source files only; never copy data/ or results/ or other caches.
 files=subprocess.check_output(['git','-C',str(src),'ls-files','-z']).decode().split('\0')
 for rel in files:
  q=pathlib.Path(rel)
  if not rel or q.suffix!='.py' or q.parts[0] in ('data','results','cache','assets') or not (src/q).is_file():continue
  dest=bt/q;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src/q,dest)
 # exact required MOT17 validation inputs and writable copies of ECC files.
 cache=bt/'cache';cache.mkdir(parents=True,exist_ok=True)
 for n in ['det_bytetrack_ablation.pkl']+[s+'.json' for s in me.SEQS]:
  shutil.copy2(src/'cache'/n,cache/n)
 ann=dst/'data_mirror/MOT17/annotations/val_half.json';ann.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(e/'data_mirror/MOT17/annotations/val_half.json',ann)
 (p/'boost_stage.json').write_text(json.dumps({'seconds':time.monotonic()-t,'source_commit':subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD']).decode().strip(),'cache_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in cache.iterdir()}},indent=2))
 return dst
for c in ref['conditions']:
 t=time.monotonic(); q={'host':c['host'],'transform':c['transform'],'arms':[],'status':'RUNNING'};results.append(q);save()
 try:
  boost=c['host']=='BoostTrack online'
  if boost and staging is None:staging=stage_boost()
  host={'ByteTrack (official setting)':'official','ByteTrack (ultralytics setting)':'ultra','OC-SORT':'ocsort'}.get(c['host'])
  for arm,key in [('NATIVE','native'),('V7f','v7f')]:
   n=c[key+'_run']; a={'name':n,'expected':c[key]};q['arms'].append(a)
   script=r/'tools/v7/external'/('boosttrack_v7.py' if boost else 'mot17_bytetrack_v7.py')
   cmd=[sys.executable,'-B',str(p/'namespace_wrapper.py'),str(script),'--system',arm+'@t:'+c['transform'],'--name',n,'--root',str(root)]
   if boost:cmd+=['--pixel-free']
   else:cmd+=['--host',host,'--stream','st']
   env=dict(os.environ);env['ACMOT_EXT']=str(staging if boost else e)
   st=time.monotonic()
   with (p/(n+'.log')).open('w') as out: cp=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,cwd=p,env=env,timeout=240)
   a['tracking_seconds']=time.monotonic()-st;a['exit_code']=cp.returncode
   if cp.returncode:raise RuntimeError('runner failed: '+n+'.log')
   st=time.monotonic()
   with contextlib.redirect_stdout(io.StringIO()):tab=me.table(root,[n])[n]
   a['evaluation_seconds']=time.monotonic()-st;a['obtained']=tab;a['diff']=differences(c[key],tab['pooled'])
   want=dev['mot17_boosttrack' if boost else 'mot17_bytetrack_ocsort_c1'][n]
   a['dev_diff']=differences(want,tab['pooled']);a['exact']=all(tab['pooled'][k]==v for k,v in c[key].items())
   a['status']='PASS' if not a['diff'] and not a['dev_diff'] else 'FAIL';save()
   print(n,a['status'],'seconds',round(a['tracking_seconds']+a['evaluation_seconds'],2),'diff',a['diff'],a['dev_diff'],flush=True)
   if a['status']!='PASS':raise ValueError('Pooled gate mismatch: '+n)
  st=time.monotonic(); q['bootstrap']=boot(c['native_run'],c['v7f_run']);q['bootstrap_seconds']=time.monotonic()-st
  q['bootstrap_diff']={k:differences(v,q['bootstrap'][k]) for k,v in c['bootstrap'].items()};q['bootstrap_diff']={k:v for k,v in q['bootstrap_diff'].items() if v}
  x,y=[a['obtained']['per_seq'] for a in q['arms']]; per={s:y[s]['HOTA']-x[s]['HOTA'] for s in me.SEQS};q['per_seq_dHOTA']=per;q['per_seq_diff']=differences(c['per_seq_dHOTA'],per)
  w=sum(v>=.01 for v in per.values());loss=sum(v<=-.01 for v in per.values());q['wins_ties_losses']=[w,7-w-loss,loss]
  h=q['bootstrap']['HOTA']; q['verdict']='identical output' if x==y else 'significant recovery' if h['ci_lo']>0 else 'significant degradation' if h['ci_hi']<0 else 'no significant change'
  q['status']='PASS' if not q['bootstrap_diff'] and not q['per_seq_diff'] and q['wins_ties_losses']==c['wins_ties_losses'] and q['verdict']==c['verdict'] else 'FAIL'
 except Exception as exc:
  q['status']='FAIL' if isinstance(exc,ValueError) else 'BLOCKED';q['error']=str(exc);q['traceback']=traceback.format_exc()
 finally:
  q['wall_seconds']=time.monotonic()-t;save();print(c['host'],c['transform'],q['status'],round(q['wall_seconds'],2),'bootstrap diff',q.get('bootstrap_diff'),'error',q.get('error'),flush=True)
 if q['status']!='PASS':sys.exit(1)
print('ALL CALIBRATION GATES PASS',flush=True)
