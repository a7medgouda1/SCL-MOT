import sys,pathlib,json,hashlib,time,collections,pickle,platform,inspect,textwrap,numpy as np
X=pathlib.Path(__file__).resolve().parent; P6=X.parent/'phase6'
sys.path.insert(0,str(P6))
from kitti_common import lockcheck,setup,combine,track,metrics
from tools.v7 import systems
import acmot_v7
from acmot_v7 import V7Layer
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
start=time.monotonic(); L0=lockcheck()
assert h(X/'PLAN.json')==(X/'PLAN_SHA256.txt').read_text().split()[0]
assert not (X/'RESULTS.json').exists()
dev,ke=setup()
dev.out_dir=lambda split:X/'outputs/v7'/split; ke.ROOT=X
c4={r['name']:r for r in json.loads((P6/'C4_core_results.json').read_text())['conditions']}
keys=['HOTA_avg','DetA_avg','AssA_avg','MOTA_avg','IDF1_avg','FP_sum','FN_sum','IDS_sum']
# rescue increment: frozen step() source with the rescue literal turned into an attribute
src=textwrap.dedent(inspect.getsource(V7Layer.step)); OLD='+ 1e-3'
assert src.count(OLD)==3,src.count(OLD)
ns={}; exec(compile(src.replace(OLD,'+ self._rinc'),'<v7_step_inc>','exec'),acmot_v7.__dict__,ns)
class IncLayer(V7Layer):
 _rinc=1e-3
 step=ns['step']
V7f=dict(systems.SYSTEMS['V7f'])
WIN={'w05':5,'w20':20,'chkw10':10}
INC={'inc0005':5e-4,'inc005':5e-3,'chkinc0010':1e-3}
for n,w in WIN.items():systems.SYSTEMS['REVW_'+n]=dict(V7f,window=w)
for n in INC:systems.SYSTEMS['REVW_'+n]=dict(V7f)
LAYER={n:type('Inc_'+n,(IncLayer,),{'_rinc':v}) for n,v in INC.items()}
VARIANTS=['w05','w20','inc0005','inc005']; CHECK=['chkw10','chkinc0010']
orig=acmot_v7.V7Layer
def run(det,host,system,layer=None):
 acmot_v7.V7Layer=layer or orig
 try:return track(dev,ke,det,system,host)
 finally:acmot_v7.V7Layer=orig
def pk(system,det):return sorted((X/'outputs/v7/kitti'/system/det).glob('*.trk.pkl'))
def tracks(system,det):return {f.name:pickle.load(open(f,'rb'))['tracks_txt'] for f in pk(system,det)}
def exercise(system,det):
 c=collections.Counter();r=0
 for f in pk(system,det):
  for a in pickle.load(open(f,'rb'))['audit']:c[a.get('regime','?')]+=1;r+=int(a.get('n_rescued',0) or 0)
 return dict(modes=dict(c),n_rescued=r)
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
res=dict(plan_sha256=h(X/'PLAN.json'),machine=platform.platform()+' '+platform.processor(),lock_before=L0['count'],state='IN_PROGRESS',equivalence={},references={},rows=[])
def save():
 t=X/'RESULTS.tmp';t.write_text(json.dumps(dict(res,wall_seconds=time.monotonic()-start),indent=2,default=float)+'\n');t.replace(X/'RESULTS.partial.json')
suf='@trk:ocsort'; run('yolov8','ocsort','V7f'+suf); ref=tracks('V7f'+suf,'yolov8'); assert len(ref)==21
for n in CHECK:
 run('yolov8','ocsort','REVW_'+n+suf,LAYER.get(n)); got=tracks('REVW_'+n+suf,'yolov8')
 same=(got==ref); res['equivalence'][n]=dict(sequences=len(got),byte_identical=same); save()
 assert same,n
print('equivalence check passed',flush=True)
for det in ('yolov8','rtdetr'):
 for host,suf in [('bytetrack',''),('ocsort','@trk:ocsort'),('botsort','@trk:botsort')]:
  if host=='botsort' and not (X/'IMAGES_OK').exists():
   res['references'][f'{det}/{host}']=dict(status='SKIPPED_IMAGES');save();continue
  t0=time.monotonic(); A=run(det,host,'V7f'+suf); mA=metrics(ke,A)['pooled']
  want=c4[f'{det}/{host}/identity/V7f_vs_Native']['metrics']['pooled']['HOTA_avg']
  res['references'][f'{det}/{host}']=dict(HOTA_avg=mA['HOTA_avg'],mac_phase6_HOTA_avg=want,diff_vs_mac=mA['HOTA_avg']-want,**exercise('V7f'+suf,det),seconds=time.monotonic()-t0)
  save()
  for n in VARIANTS:
   t0=time.monotonic(); sy='REVW_'+n+suf
   row=dict(name=f'{det}/{host}/{n}',detector=det,host=host,variant=n,system=sy,status='RUNNING'); res['rows'].append(row); save()
   B=run(det,host,sy,LAYER.get(n))
   row.update(status='PASS',pooled={k:float(v) for k,v in metrics(ke,B)['pooled'].items() if k in keys},reference={k:float(mA[k]) for k in keys},paired=boots(A,B),**exercise(sy,det),seconds=time.monotonic()-t0)
   print(row['name'],'dHOTA',round(row['paired']['HOTA_avg']['diff'],4),'dIDS',row['paired']['IDS_sum']['diff'],row['modes'],row['n_rescued'],flush=True); save()
L1=lockcheck(); res['lock_after']=L1['count']
rows=[r for r in res['rows'] if r['status']=='PASS']
last=0.
for i,r in enumerate(sorted(rows,key=lambda q:q['paired']['HOTA_avg']['p_two_sided'])):
 last=max(last,min(1.,(len(rows)-i)*r['paired']['HOTA_avg']['p_two_sided'])); r['HOTA_Holm_p']=last; r['HOTA_Holm_reject_0_05']=last<.05
res['summary']=dict(n_comparisons=len(rows),max_abs_dHOTA=max(abs(r['paired']['HOTA_avg']['diff']) for r in rows),holm_significant=[r['name'] for r in rows if r['HOTA_Holm_reject_0_05']])
res['state']='COMPLETE' if len(rows)==24 else 'PARTIAL'
(X/'RESULTS.json').open('x').write(json.dumps(dict(res,wall_seconds=time.monotonic()-start),indent=2,default=float)+'\n')
print('W_RESCUE COMPLETE',json.dumps(res['summary']),flush=True)
