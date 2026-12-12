import pathlib,os,sys,json,time,hashlib,importlib.util,contextlib,io,numpy as np
from tools.v7.mot17_eval_v7 import load_mot17_eval
from tools.v7 import systems
import acmot_v7
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase4';e=pathlib.Path(os.environ['ACMOT_EXT']);start=time.monotonic()
sys.path.insert(0,str(p))
from ablation_partitions import PartitionLayer
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items())
plan=json.loads((p/'ablation_plan.json').read_text());planhash=hashlib.sha256((p/'ablation_plan.json').read_bytes()).hexdigest()
msp=importlib.util.spec_from_file_location('motrunner',r/'tools/v7/external/mot17_bytetrack_v7.py');m=importlib.util.module_from_spec(msp);msp.loader.exec_module(m)
original=acmot_v7.V7Layer
me=load_mot17_eval();old=d/'phase1/runs';out=p/'ablation_runs';keys=['HOTA','DetA','AssA','MOTA','IDF1','FP','FN','IDS']
results=[];fn=p/'ablation_results.json'
if fn.exists():
 results=json.loads(fn.read_text())['conditions']
 assert json.loads(fn.read_text())['plan_sha256']==planhash
def save():
 tmp=fn.with_suffix('.tmp');tmp.write_text(json.dumps({'plan_sha256':planhash,'protocol':plan,'conditions':results,'wall_seconds_this_session':time.monotonic()-start},indent=2)+'\n');os.replace(tmp,fn)
def paired(A,B):
 seq=me.SEQS;ma=me.combine([A[s] for s in seq]);mb=me.combine([B[s] for s in seq]);rng=np.random.default_rng(42);v=np.empty((10000,len(keys)));cache={}
 for i in range(10000):
  idx=tuple(rng.integers(0,len(seq),len(seq)))
  if idx not in cache:
   a=me.combine([A[seq[j]] for j in idx]);b=me.combine([B[seq[j]] for j in idx]);cache[idx]=[b[k]-a[k] for k in keys]
  v[i]=cache[idx]
 return {k:dict(diff=mb[k]-ma[k],ci_lo=float(np.percentile(v[:,i],2.5)),ci_hi=float(np.percentile(v[:,i],97.5)),p_le0=float((v[:,i]<=0).mean()),p_ge0=float((v[:,i]>=0).mean())) for i,k in enumerate(keys)}
for host,pre in [('official','BY_official'),('ultra','BY_ultra'),('ocsort','OC')]:
 for tf in ['identity','scale05']:
  refname=pre+'_st_V7f'+('' if tf=='identity' else '_t_scale05')
  natname=pre+'_st_BASELINE' if tf=='identity' else pre+'_st_NATIVE_t_scale05'
  A=me.evaluate(old,refname);native=me.table(old,[natname])[natname];ref=me.table(old,[refname])[refname]
  for label,v in plan['variants'].items():
   name=f'ABL_{host}_{tf}_{label}'
   if any(x['name']==name and x['status']=='PASS' for x in results):continue
   st=time.monotonic();q={'name':name,'host':host,'transform':tf,'variant':label,'status':'RUNNING','reference':ref['pooled'],'native':native['pooled']};results.append(q);save()
   try:
    if 'partition' in v:
     acmot_v7.V7Layer=type('RevisionPartition',(PartitionLayer,),{'partition':v['partition']})
    else:acmot_v7.V7Layer=original
    ov=v.get('overrides',{});sysname='V7f'+''.join('@'+k+'='+str(val) for k,val in ov.items())+('' if tf=='identity' else '@t:scale05')
    q['system']=sysname
    sys.argv=['ablation','--system',sysname,'--stream','st','--host',host,'--name',name,'--root',str(out)]
    m.main()
    with contextlib.redirect_stdout(io.StringIO()):
     q['metrics']=me.table(out,[name])[name];q['paired_variant_minus_v7f']=paired(A,me.evaluate(out,name))
    q['status']='PASS';print('ABL',name,'HOTA',q['metrics']['pooled']['HOTA'],'delta',q['paired_variant_minus_v7f']['HOTA'],flush=True)
   except BaseException as ex:
    q['status']='FAIL';q['error']=repr(ex);raise
   finally:
    acmot_v7.V7Layer=original;q['seconds']=time.monotonic()-st;save()
assert len([x for x in results if x['status']=='PASS'])==54
assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items())
print('ABLATION COMPLETE 54 LOCK',len(lock),flush=True)
