import sys,pathlib,json,hashlib,time,collections,contextlib,io,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from kitti_common import *
from kitti_variants import MotionOnly,ClasswiseLayer,PartitionLayer
from tools.v7 import systems
from tools.v7.bootstrap import paired
import acmot_v7
start=time.monotonic();lockcheck();dev,ke=setup()
gate=json.loads((p/'C3_gate.json').read_text());assert gate['status'] in ('NEW BASELINE','PASS')
plan=json.loads((p/'kitti_c4_plan.json').read_text());ab=json.loads((d/'phase4/ablation_plan.json').read_text())['variants']
keys=['HOTA_avg','DetA_avg','AssA_avg','MOTA_avg','IDF1_avg','FP_sum','FN_sum','IDS_sum']
seeds=[42,1,2,3,4];rows=[];f=p/'C4_core_results.json'
if f.exists():rows=json.loads(f.read_text())['conditions']
def save():write('C4_core_results.json',{'designation':gate['status'],'protocol':plan,'conditions':rows,'seconds_this_session':time.monotonic()-start,'lock':lockcheck()})
def pool(arr,idx):
 out={}
 for c in ke.CLASSES:
  def sumfield(section,k):
   a=np.asarray([s[c][section][k] for s in arr]);return np.add.accumulate(a[idx],axis=1)[:,-1]
  tp=sumfield('HOTA','HOTA_TP');fn=sumfield('HOTA','HOTA_FN');fp=sumfield('HOTA','HOTA_FP')
  a=np.asarray([s[c]['HOTA']['AssA']*s[c]['HOTA']['HOTA_TP'] for s in arr]);aa=np.add.accumulate(a[idx],axis=1)[:,-1]/np.maximum(1.,tp)
  da=tp/np.maximum(1,tp+fn+fp)
  ct=sumfield('CLEAR','CLR_TP');miss=sumfield('CLEAR','CLR_FN');false=sumfield('CLEAR','CLR_FP');ids=sumfield('CLEAR','IDSW');it=sumfield('Identity','IDTP')
  v=dict(HOTA=100*np.sqrt(da*aa).mean(1),DetA=100*da.mean(1),AssA=100*aa.mean(1),MOTA=100*(ct-false-ids)/np.maximum(1.,ct+miss),IDF1=100*it/np.maximum(1.,it+.5*sumfield('Identity','IDFP')+.5*sumfield('Identity','IDFN')),FP=false,FN=miss,IDS=ids)
  for k,z in v.items():out[k]=out.get(k,0)+z
 return {k+('_sum' if k in ('FP','FN','IDS') else '_avg'):v if k in ('FP','FN','IDS') else v/2 for k,v in out.items()}
def boots(A,B):
 n=len(A);assert n==len(B);idx=np.arange(n)[None,:];pa,pb=pool(A,idx),pool(B,idx)
 for arr,raw in [(A,pa),(B,pb)]:
  want=combine(ke,arr)
  assert all(abs(float(raw[k][0])-want[k])<1e-7 for k in keys)
 res={}
 for seed in seeds:
  idx=np.random.default_rng(seed).integers(0,n,(10000,n));a,b=pool(A,idx),pool(B,idx);out={}
  for k in keys:
   x=b[k]-a[k];lo,hi=np.percentile(x,[2.5,97.5]);out[k]=dict(diff=float(pb[k][0]-pa[k][0]),ci_lo=float(lo),ci_hi=float(hi),p_le0=float((x<=0).mean()),p_ge0=float((x>=0).mean()))
  res[str(seed)]=out
 return res
orig=acmot_v7.V7Layer
def execute(det,host,tf,label,system,refsystem,layer=None,family='ablation'):
 name=f'{det}/{host}/{tf}/{label}'
 if any(x['name']==name and x['status']=='PASS' for x in rows):return
 st=time.monotonic();row={'name':name,'family':family,'detector':det,'host':host,'transform':tf,'variant':label,'system':system,'reference_system':refsystem,'status':'RUNNING'};rows.append(row);save()
 try:
  acmot_v7.V7Layer=orig;A=track(dev,ke,det,refsystem,host)
  acmot_v7.V7Layer=layer or orig;B=track(dev,ke,det,system,host)
  row['metrics']=metrics(ke,B);row['reference']=metrics(ke,A);row['seeds']=boots(A,B);row['status']='PASS'
  print('C4',name,row['metrics']['pooled']['HOTA_avg'],row['seeds']['42']['HOTA_avg'],flush=True)
 except Exception as ex:row['status']='FAIL';row['error']=repr(ex);print('CELL FAILED',name,repr(ex),flush=True)
 finally:acmot_v7.V7Layer=orig;row['seconds']=time.monotonic()-st;save()
# Baseline vs V7f, original and shifted, all three declared hosts.
for det in ('yolov8','rtdetr'):
 for host,suf in [('bytetrack',''),('ocsort','@trk:ocsort'),('botsort','@trk:botsort')]:
  for tf in ('identity','scale05'):
   tr='' if tf=='identity' else '@t:scale05';ref='V7f'+tr+suf;native='NATIVE'+tr+suf
   execute(det,host,tf,'V7f_vs_Native',ref,native,family='native')
   for label,v in ab.items():
    name='REV20261201_'+label;systems.SYSTEMS[name]=dict(systems.SYSTEMS['V7f'],**v.get('overrides',{}))
    layer=type('RevPartition',(PartitionLayer,),{'partition':v['partition']}) if 'partition' in v else None
    execute(det,host,tf,label,name+tr+suf,ref,layer)
   for label,layer in [('motion_only',MotionOnly),('classwise',ClasswiseLayer)]:
    name='REV20261201_'+label;systems.SYSTEMS[name]=dict(systems.SYSTEMS['V7f'])
    execute(det,host,tf,label,name+tr+suf,ref,layer)
  if host=='botsort':
   execute(det,host,'identity','step5_off','V7f@motion=0'+suf,'V7f'+suf,family='step5')
# Holm family summary over completed core rows (additional QM family produced separately).
o={}
for family in sorted(set(x['family'] for x in rows if x['status']=='PASS')):
 group=[x for x in rows if x['family']==family and x['status']=='PASS'];q={'size':len(group),'holm':{},'max_endpoint_changes':{},'ci_label_changes':[]}
 def lab(v):return 1 if v['ci_lo']>0 else -1 if v['ci_hi']<0 else 0
 for seed in seeds:
  q['holm'][str(seed)]={}
  for k in keys:
   vals=sorted((min(1,2*min(x['seeds'][str(seed)][k]['p_le0'],x['seeds'][str(seed)][k]['p_ge0'])),x['name']) for x in group);last=0.;z={}
   for i,(pv,name) in enumerate(vals):last=min(1,max(last,(len(vals)-i)*pv));z[name]={'raw_p':pv,'holm_p':last,'significant':last<.05}
   q['holm'][str(seed)][k]=z
 for k in keys:
  q['max_endpoint_changes'][k]=max(abs(x['seeds'][str(s)][k][end]-x['seeds']['42'][k][end]) for x in group for s in seeds[1:] for end in ('ci_lo','ci_hi'))
  for x in group:
   for s in seeds[1:]:
    if lab(x['seeds'][str(s)][k])!=lab(x['seeds']['42'][k]):q['ci_label_changes'].append({'cell':x['name'],'metric':k,'seed':s})
 q['expected_size']={'native':12,'ablation':132,'step5':2}[family];q['complete']=q['size']==q['expected_size'];o[family]=q
write('C4_core_holm.json',o);print('C4 CORE DONE',len(rows),'LOCK',lockcheck()['count'],flush=True)
