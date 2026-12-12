import sys,pathlib,json,hashlib,time,collections,pickle,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from kitti_common import *
from tools.v7 import systems
from tools import run_policy_validation as rp
start=time.monotonic();lockcheck();dev,ke=setup()
assert json.loads((p/'C3_REVIEW_CORRECTIONS_20261201.json').read_text())['status']=='APPROVED WITH CORRECTIONS'
keys=['HOTA_avg','DetA_avg','AssA_avg','MOTA_avg','IDF1_avg','FP_sum','FN_sum','IDS_sum']
seeds=[42,1,2,3,4]
f=p/'C4_qm_results.json'
rows=json.loads(f.read_text())['conditions'] if f.exists() else []
def save():
 write(f.name,{'protocol':'C2: prior 10 frames, empirical tie midranks, linear interpolation, clipped tails, same-stream oracle and LOSO (other 20 original streams), both identity and halved scores. Native host, unchanged boxes/order. Separate frozen reference cache checked before patch.','expected':8,'conditions':rows,'seconds_this_session':time.monotonic()-start,'lock':lockcheck()})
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

origcd=rp.CachedDetector
def reference(det,host,system):
 subset(ke,host)
 base,ov,tf,floor,botsort=systems.parse(system)
 stamp=dict(code_sha=dev._code_sha(),spec=dict(ov,name=base),transform=tf,floor=floor,botsort=botsort)
 stamps=[]
 for seq in ke.seqs():
  path=p/'outputs/v7/kitti'/system/det/(seq+'.trk.pkl')
  assert path.is_file(),str(path)
  data=pickle.load(path.open('rb'))
  assert data['v7_stamp']==stamp,(system,seq,'reference stamp mismatch')
  stamps.append(data['v7_stamp'])
 path=p/'outputs/v7/kitti_trackeval'/det/system.replace('@','__')/'per_seq.pkl'
 assert path.is_file(),str(path)
 data=pickle.load(path.open('rb'));assert data['stamp']==stamps and len(data['per'])==len(ke.seqs())
 return data['per']
class QMDetector(origcd):
 variant='oracle';ref=None;tf=None
 def __init__(self,npz_path,transform=None,cached_nms=.45):
  assert transform==self.tf
  super().__init__(npz_path,transform=None,cached_nms=cached_nms)
  history=[];by={};seq=pathlib.Path(npz_path).stem
  for i in range(1,self.frames+1):
   raw=self.by_res[736].get(i)
   a=raw.copy() if raw is not None else np.empty((0,7),dtype=np.float32)
   s=a[:,5].copy()
   x=s.copy() if transform is None else self.TRANSFORMS[transform](np.clip(s,1e-6,1-1e-6))
   if history and sum(len(h[0]) for h in history):
    xs=np.sort(np.concatenate([h[0] for h in history]))
    ys=np.sort(np.concatenate([h[1] for h in history])) if self.variant=='oracle' else self.ref[seq]
    assert len(xs) and len(ys)
    ux,idx,cnt=np.unique(xs,return_index=True,return_counts=True)
    rank=idx+(cnt-1)/2
    y=np.interp(rank*(len(ys)-1)/max(1,len(xs)-1),np.arange(len(ys)),ys)
    a[:,5]=np.interp(x,ux,y)
   else:a[:,5]=x
   if raw is not None:assert np.array_equal(a[:,:5],raw[:,:5]) and np.array_equal(a[:,6:],raw[:,6:])
   by[i]=a;history.append((x,s));history=history[-10:]
  self.by_res[736]=by
for det,host,suf in [('rtdetr','bytetrack',''),('yolov8','ocsort','@trk:ocsort')]:
 subset(ke,host);cache=pathlib.Path(dev.SPLITS['kitti']['native'])/det
 raw={}
 for seq in ke.seqs():
  with np.load(cache/(seq+'.npz'),allow_pickle=False) as z:
   a=z['det_736'];raw[seq]=a[np.isin(a[:,6],[0,2]),5]
 refs={seq:np.sort(np.concatenate([a for k,a in raw.items() if k!=seq])) for seq in raw}
 for tf in ['scale05','identity']:
  tr='' if tf=='identity' else '@t:scale05'
  native='NATIVE'+tr+suf;v7='V7f'+tr+suf
  assert rp.CachedDetector is origcd
  A=reference(det,host,v7);N=reference(det,host,native)
  for variant in ['oracle','loso']:
   name=f'{det}/{host}/{tf}/{variant}'
   if any(x['name']==name and x['status']=='PASS' for x in rows):continue
   assert not any(x['name']==name for x in rows),'Prior non-PASS attempt; inspect before retry'
   sysname='REV20261201_QM2_'+variant
   systems.SYSTEMS[sysname]=dict(systems.SYSTEMS['NATIVE'])
   system=sysname+tr+suf
   row={'name':name,'detector':det,'host':host,'transform':tf,'variant':variant,'system':system,'reference_system':v7,'native_system':native,'status':'RUNNING','designation':'new analysis; original-score host reproduced at published precision'}
   rows.append(row);save();st=time.monotonic()
   rp.CachedDetector=type('QMInput',(QMDetector,),{'variant':variant,'ref':refs,'tf':None if tf=='identity' else tf})
   try:
    B=track(dev,ke,det,system,host)
   except BaseException as e:
    row.update(status='FAIL',error=repr(e),seconds=time.monotonic()-st);save();raise
   finally:rp.CachedDetector=origcd
   try:
    row.update(metrics=metrics(ke,B),reference=metrics(ke,A),native=metrics(ke,N),seeds=boots(A,B),qm_minus_native_seeds=boots(N,B))
    row['status']='PASS'
   except BaseException as e:
    row.update(status='FAIL',error=repr(e));raise
   finally:row['seconds']=time.monotonic()-st;save()
   print('QM',name,row['metrics']['pooled']['HOTA_avg'],row['seeds']['42']['HOTA_avg'],flush=True)
assert len(rows)==8==len({x['name'] for x in rows}) and all(x['status']=='PASS' for x in rows)
def holm(field):
 q={'size':len(rows),'expected_size':8,'complete':True,'holm':{},'max_endpoint_changes':{},'ci_label_changes':[],'holm_label_changes':[]}
 def lab(v):return 1 if v['ci_lo']>0 else -1 if v['ci_hi']<0 else 0
 for seed in seeds:
  q['holm'][str(seed)]={}
  for k in keys:
   vals=sorted((min(1,2*min(x[field][str(seed)][k]['p_le0'],x[field][str(seed)][k]['p_ge0'])),x['name']) for x in rows);last=0.;z={}
   for i,(pv,name) in enumerate(vals):
    last=min(1,max(last,(len(vals)-i)*pv));z[name]={'raw_p':pv,'holm_p':last,'significant':last<.05}
   q['holm'][str(seed)][k]=z
 for k in keys:
  q['max_endpoint_changes'][k]=max(abs(x[field][str(s)][k][end]-x[field]['42'][k][end]) for x in rows for s in seeds[1:] for end in ('ci_lo','ci_hi'))
  for x in rows:
   for s in seeds[1:]:
    if lab(x[field][str(s)][k])!=lab(x[field]['42'][k]):q['ci_label_changes'].append({'cell':x['name'],'metric':k,'seed':s})
    if q['holm'][str(s)][k][x['name']]['significant']!=q['holm']['42'][k][x['name']]['significant']:q['holm_label_changes'].append({'cell':x['name'],'metric':k,'seed':s})
 return q
write('C4_qm_holm.json',{'qm_vs_scl':holm('seeds'),'qm_vs_native':holm('qm_minus_native_seeds'),'lock':lockcheck()})
print('QM COMPLETE',len(rows),'LOCK',lockcheck()['count'],flush=True)
