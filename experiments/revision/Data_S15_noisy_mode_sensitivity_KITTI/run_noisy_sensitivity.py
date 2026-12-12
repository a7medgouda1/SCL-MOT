import sys,pathlib,json,hashlib,time,collections,pickle,platform,numpy as np
X=pathlib.Path(__file__).resolve().parent; P6=X.parent/'phase6'
sys.path.insert(0,str(P6))
from kitti_common import lockcheck,setup,combine,track,metrics
from tools.v7 import systems
import acmot_v7
from acmot_v7 import V7Layer
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
start=time.monotonic(); lockcheck()
assert h(X/'PLAN.json')==(X/'PLAN_SHA256.txt').read_text().split()[0]
assert not (X/'RESULTS.json').exists()
plan=json.loads((X/'PLAN.json').read_text())
dev,ke=setup()
# all writes go to this folder, never to phase6
dev.out_dir=lambda split:X/'outputs/v7'/split; ke.ROOT=X
c4={r['name']:r for r in json.loads((P6/'C4_core_results.json').read_text())['conditions']}
keys=['HOTA_avg','DetA_avg','AssA_avg','MOTA_avg','IDF1_avg','FP_sum','FN_sum','IDS_sum']

class CutLayer(V7Layer):
 cut=0.5
 def reset(self):
  super().reset()
  assert int(self.spec.rho_frames)==0 and self.rho_hist.maxlen is None
  f=0.5/self.cut
  class Hist(collections.deque):
   def append(s,x):collections.deque.append(s,x*f)
  self.rho_hist=Hist()
class CapLayer(V7Layer):
 cap=0.95
 def step(self,boxes,scores,motion=None,classes=None):
  dec=super().step(boxes,scores,motion,classes); s=self.spec; lg=dec.log
  if s.motion and (s.motion_regime=='always' or lg['regime']=='noisy'):
   m=min(self.cap,1.0-(1.0-self.host.match)/max(1.0,lg['motion_ratio']))
   dec.match=m; lg['match']=m
  return dec
VARIANTS={'cut04':type('Cut04',(CutLayer,),{'cut':0.4}),'cut06':type('Cut06',(CutLayer,),{'cut':0.6}),
 'cap090':type('Cap090',(CapLayer,),{'cap':0.90}),'cap099':type('Cap099',(CapLayer,),{'cap':0.99})}
CHECK={'chkcut05':type('Cut05',(CutLayer,),{'cut':0.5}),'chkcap095':type('Cap095',(CapLayer,),{'cap':0.95})}
for n in list(VARIANTS)+list(CHECK):systems.SYSTEMS['REVC_'+n]=dict(systems.SYSTEMS['V7f'])
orig=acmot_v7.V7Layer
def run(det,host,system,layer=None):
 acmot_v7.V7Layer=layer or orig
 try:return track(dev,ke,det,system,host)
 finally:acmot_v7.V7Layer=orig
def tracks(system,det):
 return {f.name:pickle.load(open(f,'rb'))['tracks_txt'] for f in sorted((X/'outputs/v7/kitti'/system/det).glob('*.trk.pkl'))}
def modes(system,det):
 c=collections.Counter()
 for f in sorted((X/'outputs/v7/kitti'/system/det).glob('*.trk.pkl')):c.update(a.get('regime','?') for a in pickle.load(open(f,'rb'))['audit'])
 return dict(c)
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
  want=combine(ke,arr);assert all(abs(float(raw[k][0])-want[k])<1e-7 for k in keys)
 idx=np.random.default_rng(42).integers(0,n,(10000,n));a,b=pool(A,idx),pool(B,idx);out={}
 for k in keys:
  x=b[k]-a[k];lo,hi=np.percentile(x,[2.5,97.5])
  out[k]=dict(diff=float(pb[k][0]-pa[k][0]),ci_lo=float(lo),ci_hi=float(hi),p_two_sided=float(min(1,2*min((x<=0).mean(),(x>=0).mean()))))
 return out
res=dict(plan_sha256=h(X/'PLAN.json'),machine=platform.platform()+' '+platform.processor(),state='IN_PROGRESS',equivalence={},references={},rows=[])
def save():
 t=X/'RESULTS.tmp';t.write_text(json.dumps(dict(res,wall_seconds=time.monotonic()-start),indent=2,default=float)+'\n');t.replace(X/'RESULTS.partial.json')
# 1) equivalence check on yolov8 / ocsort
suf='@trk:ocsort'; run('yolov8','ocsort','V7f'+suf); ref=tracks('V7f'+suf,'yolov8'); assert len(ref)==21
for n,L in CHECK.items():
 run('yolov8','ocsort','REVC_'+n+suf,L); got=tracks('REVC_'+n+suf,'yolov8')
 same=(got==ref); res['equivalence'][n]=dict(sequences=len(got),byte_identical=same); save()
 assert same,n
print('equivalence check passed',flush=True)
# 2) cells
for det in ('yolov8','rtdetr'):
 for host,suf in [('bytetrack',''),('ocsort','@trk:ocsort'),('botsort','@trk:botsort')]:
  t0=time.monotonic(); A=run(det,host,'V7f'+suf); mA=metrics(ke,A)['pooled']
  want=c4[f'{det}/{host}/identity/V7f_vs_Native']['metrics']['pooled']['HOTA_avg']
  res['references'][f'{det}/{host}']=dict(HOTA_avg=mA['HOTA_avg'],phase6_HOTA_avg=want,modes=modes('V7f'+suf,det),seconds=time.monotonic()-t0)
  save(); assert abs(mA['HOTA_avg']-want)<1e-9,(det,host,mA['HOTA_avg'],want)
  for n,L in VARIANTS.items():
   t0=time.monotonic(); sy='REVC_'+n+suf
   row=dict(name=f'{det}/{host}/{n}',detector=det,host=host,variant=n,system=sy,status='RUNNING'); res['rows'].append(row); save()
   B=run(det,host,sy,L)
   row.update(status='PASS',pooled={k:float(v) for k,v in metrics(ke,B)['pooled'].items() if k in keys},reference={k:float(mA[k]) for k in keys},paired=boots(A,B),modes=modes(sy,det),seconds=time.monotonic()-t0)
   print(row['name'],'dHOTA',round(row['paired']['HOTA_avg']['diff'],4),row['modes'],flush=True); save()
lockcheck()
rows=res['rows']; assert len(rows)==24 and all(r['status']=='PASS' for r in rows)
last=0.
for i,r in enumerate(sorted(rows,key=lambda q:q['paired']['HOTA_avg']['p_two_sided'])):
 last=max(last,min(1.,(len(rows)-i)*r['paired']['HOTA_avg']['p_two_sided'])); r['HOTA_Holm_p']=last; r['HOTA_Holm_reject_0_05']=last<.05
res['summary']=dict(max_abs_dHOTA=max(abs(r['paired']['HOTA_avg']['diff']) for r in rows),holm_significant=[r['name'] for r in rows if r['HOTA_Holm_reject_0_05']])
res['state']='COMPLETE'; res['frozen_hashes_match']=12
(X/'RESULTS.json').open('x').write(json.dumps(dict(res,wall_seconds=time.monotonic()-start),indent=2,default=float)+'\n')
print('NOISY SENSITIVITY COMPLETE',json.dumps(res['summary']),flush=True)
