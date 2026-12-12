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
seeds=[42,1,2,3,4];rows=[];f=p/'C4_qm_results.json'
if f.exists():rows=json.loads(f.read_text())['conditions']
def save():write('C4_qm_results.json',{'designation':gate['status'],'protocol':plan,'conditions':rows,'seconds_this_session':time.monotonic()-start,'lock':lockcheck()})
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
 except BaseException as ex:row['status']='FAIL';row['error']=repr(ex);raise
 finally:acmot_v7.V7Layer=orig;row['seconds']=time.monotonic()-st;save()

from tools import run_policy_validation as rp
origcd=rp.CachedDetector
class QMDetector(origcd):
 variant='oracle'
 ref=None
 def __init__(self,npz_path,transform=None,cached_nms=.45):
  assert transform=='scale05'
  super().__init__(npz_path,transform=None,cached_nms=cached_nms)
  ref=self.ref
  history=[];by={}
  for i in range(1,self.frames+1):
   a=np.asarray(self.by_res[736].get(i,[]),float).reshape(-1,7).copy()
   raw=a[:,5].copy();x=.5*np.clip(raw,1e-6,1-1e-6)
   if history and sum(len(h[0]) for h in history):
    xs=np.sort(np.concatenate([h[0] for h in history]));ys=np.sort(np.concatenate([h[1] for h in history])) if self.variant=='oracle' else ref[pathlib.Path(npz_path).stem]
    ux,idx,cnt=np.unique(xs,return_index=True,return_counts=True);rank=idx+(cnt-1)/2
    y=np.interp(rank*(len(ys)-1)/max(1,len(xs)-1),np.arange(len(ys)),ys)
    a[:,5]=np.interp(x,ux,y)
   else:a[:,5]=x
   by[i]=a;history.append((x,raw));history=history[-10:]
  self.by_res[736]=by
for det,host,suf in [('rtdetr','bytetrack',''),('yolov8','ocsort','@trk:ocsort')]:
 subset(ke,host);cache=pathlib.Path(dev.SPLITS['kitti']['native'])/det
 raw={}
 for s in ke.seqs():
  with np.load(cache/(s+'.npz'),allow_pickle=False) as z:
   a=z['det_736'];raw[s]=a[np.isin(a[:,6],[0,2]),5]
 refs={s:np.sort(np.concatenate([a for k,a in raw.items() if k!=s])) for s in raw}
 native='NATIVE@t:scale05'+suf;v7='V7f@t:scale05'+suf
 for variant in ['oracle','loso']:
  name='REV_QM_'+variant;systems.SYSTEMS[name]=dict(systems.SYSTEMS['NATIVE'])
  rp.CachedDetector=origcd
  # Ensure reference runs are already materialized before patching detector input.
  A=track(dev,ke,det,v7,host);N=track(dev,ke,det,native,host)
  rp.CachedDetector=type('QMInput',(QMDetector,),{'variant':variant,'ref':refs})
  try:execute(det,host,'scale05',variant,name+'@t:scale05'+suf,v7,family='qm')
  finally:rp.CachedDetector=origcd
  row=next(x for x in rows if x['name']==f'{det}/{host}/scale05/{variant}')
  B=ke.evaluate(det,name+'@t:scale05'+suf);row['native']=metrics(ke,N);row['qm_minus_native_seeds']=boots(N,B);save()
# Holm adjustment across four QM comparisons against SCL.
q={}
for seed in seeds:
 q[str(seed)]={}
 for k in keys:
  vals=sorted((min(1,2*min(x['seeds'][str(seed)][k]['p_le0'],x['seeds'][str(seed)][k]['p_ge0'])),x['name']) for x in rows);last=0.;z={}
  for i,(pv,name) in enumerate(vals):last=min(1,max(last,(len(vals)-i)*pv));z[name]={'raw_p':pv,'holm_p':last,'significant':last<.05}
  q[str(seed)][k]=z
write('C4_qm_holm.json',q);print('QM COMPLETE',len(rows),'LOCK',lockcheck()['count'],flush=True)
