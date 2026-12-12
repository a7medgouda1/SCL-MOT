import os,sys,pathlib,json,time,collections,hashlib,subprocess,contextlib,io,shutil,numpy as np,traceback
from tools.v7.mot17_eval_v7 import load_mot17_eval
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase1';e=pathlib.Path(os.environ['ACMOT_EXT'])
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items())
b6=json.loads((p/'B6_followup_restart.json').read_text());assert len(b6['conditions'])==6 and all(x['exact_track_bytes'] for x in b6['conditions'])
ref=json.loads((r/'research/final/paper2_calib_boot/calib_boot.json').read_text());dev=json.loads((r/'research/final/V7_DEV_RESULTS.json').read_text());me=load_mot17_eval();origroot=p/'runs';out=p/'C2_full_runs';out.mkdir(exist_ok=True)
t=time.monotonic();rows=[];controls={};keys=['HOTA','DetA','AssA','MOTA','IDF1'];allkeys=keys+['IDS','FP','FN']
hostmap={'ByteTrack (official setting)':('official','BY_official'),'ByteTrack (ultralytics setting)':('ultra','BY_ultra'),'OC-SORT':('ocsort','OC'),'BoostTrack online':('boost','BT7C')}
def save():
 (p/'C2_full.json').write_text(json.dumps({'protocol':'Same-stream reference: last 10 preceding frames, paired unshifted scores, cold pass-through, tie-midrank interpolation and clipped tails. LOSO: shifted preceding 10 frames as source distribution, only pooled unshifted scores from the other six sequences as target; normalized midrank interpolation. Neither mapping uses GT. Reference-informed controls, not blind. Host settings unchanged. BoostTrack online pixel-free uses original float32 score casting, ECC cache, BT emission .1. Unshifted identity controls both variants. Paired bootstrap 10000 ordered draws default_rng(42), original TrackEval combine per draw, shared indices; diff QM minus SCL. No new downloads.','controls':controls,'conditions':rows,'wall_seconds':time.monotonic()-t},indent=2,default=float)+'\n')
# Fresh writable copy of local BoostTrack inputs only. No original cache changes.
stage=p/'C2_boost_isolated'
assert not stage.exists();shutil.copytree(p/'boost_isolated',stage)
def worker(host,tf,variant,name,base=False):
 start=time.monotonic();env=dict(os.environ);env['ACMOT_EXT']=str(stage if host=='boost' else e)
 if base:
  script=r/'tools/v7/external'/('boosttrack_v7.py' if host=='boost' else 'mot17_bytetrack_v7.py')
  cmd=[sys.executable,'-B',str(p/'namespace_wrapper.py'),str(script),'--system','BASELINE','--name',name,'--root',str(out)]
  cmd+=['--pixel-free'] if host=='boost' else ['--stream','st','--host',host]
 else:cmd=[sys.executable,'-B',str(p/'namespace_wrapper.py'),str(p/'c2_qm_worker.py'),host,tf,variant,name]
 with (p/(name+'.log')).open('x') as f:rc=subprocess.run(cmd,env=env,cwd=p,stdout=f,stderr=subprocess.STDOUT,timeout=240)
 if rc.returncode:raise RuntimeError('Worker failed '+name)
 with contextlib.redirect_stdout(io.StringIO()):m=me.table(out,[name])[name]
 return {'name':name,'metrics':m,'seconds':time.monotonic()-start}
def boot(a,ar,b,br):
 A=me.evaluate(ar,a);B=me.evaluate(br,b);seq=me.SEQS;rng=np.random.default_rng(42)
 diff={k:np.empty(10000) for k in allkeys};cache={}
 with contextlib.redirect_stdout(io.StringIO()):
  ma=me.combine([A[s] for s in seq]);mb=me.combine([B[s] for s in seq])
  for i in range(10000):
   idx=tuple(rng.integers(0,len(seq),len(seq)))
   if idx not in cache:
    ra=me.combine([A[seq[j]] for j in idx]);rb=me.combine([B[seq[j]] for j in idx]);cache[idx]=[rb[k]-ra[k] for k in allkeys]
   for k,v in zip(allkeys,cache[idx]):diff[k][i]=v
 return {k:dict(diff=float(mb[k]-ma[k]),ci_lo=float(np.percentile(diff[k],2.5)),ci_hi=float(np.percentile(diff[k],97.5)),p_le0=float((diff[k]<=0).mean()),p_ge0=float((diff[k]>=0).mean())) for k in allkeys}
try:
 for label,(host,pre) in hostmap.items():
  if host=='boost':
   base=worker(host,'identity','same','QM_boost_BASELINE',True);want=dev['mot17_boosttrack']['BT7C_BASELINE_pf']
   assert all(round(base['metrics']['pooled'][k],3)==round(v,3) for k,v in want.items()),'Boost unshifted baseline gate failed'
   # Reproduce the unshifted SCL once, using original runner.
   name='QM_boost_V7f_identity_reference';env=dict(os.environ,ACMOT_EXT=str(stage))
   cmd=[sys.executable,'-B',str(p/'namespace_wrapper.py'),str(r/'tools/v7/external/boosttrack_v7.py'),'--system','V7f','--name',name,'--root',str(out),'--pixel-free']
   with (p/(name+'.log')).open('x') as f:cp=subprocess.run(cmd,env=env,cwd=p,stdout=f,stderr=subprocess.STDOUT,timeout=240)
   assert cp.returncode==0
   with contextlib.redirect_stdout(io.StringIO()):m=me.table(out,[name])[name]
   assert all(round(m['pooled'][k],3)==round(v,3) for k,v in dev['mot17_boosttrack']['BT7C_V7f_pf'].items())
   sclname,sclroot=name,out
  else:
   name=pre+'_st_BASELINE';base={'name':name,'metrics':me.table(origroot,[name])[name]};sclname,sclroot=pre+'_st_V7f',origroot
  controls[label]={'baseline':base,'scl':{'name':sclname,'metrics':me.table(sclroot,[sclname])[sclname]}};save()
  # Identity input is an extra diagnostic for both reference choices.
  q={'host':label,'transform':'identity','baseline':base['metrics']['pooled'],'scl':controls[label]['scl']['metrics']['pooled'],'variants':{},'status':'RUNNING'};rows.append(q);save()
  for variant in ['same','loso']:
   name=f'QM_{host}_identity_{variant}';v=worker(host,'identity',variant,name);q['variants'][variant]=v;save()
   v['paired_qm_minus_scl']=boot(sclname,sclroot,name,out);save();print(label,'identity',variant,v['metrics']['pooled']['HOTA'],flush=True)
  q['status']='PASS';save()
 for c in ref['conditions']:
  st=time.monotonic();label=c['host'];host,pre=hostmap[label];tf=c['transform'];q={'host':label,'transform':tf,'baseline':controls[label]['baseline']['metrics']['pooled'],'native_transformed':c['native'],'scl':c['v7f'],'variants':{},'status':'RUNNING'};rows.append(q);save()
  # Reference metrics have already passed exact reproduction gate; read original sufficient statistics.
  for variant in ['same','loso']:
   name=f'QM_{host}_{tf}_{variant}';v=worker(host,tf,variant,name);q['variants'][variant]=v;save()
   v['paired_qm_minus_scl']=boot(c['v7f_run'],origroot,name,out);save()
   print(label,tf,variant,'HOTA',v['metrics']['pooled']['HOTA'],'SCL',c['v7f']['HOTA'],flush=True)
  q['status']='PASS';q['seconds']=time.monotonic()-st;save()
 print('C2 FULL COMPLETE',len(rows),time.monotonic()-t,flush=True)
except BaseException as ex:
 if rows:rows[-1]['status']='BLOCKED';rows[-1]['error']=repr(ex)
 save();traceback.print_exc();raise
finally:
 assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());print('LOCK PASS',len(lock),flush=True)
