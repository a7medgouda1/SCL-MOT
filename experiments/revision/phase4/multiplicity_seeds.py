import os,sys,pathlib,json,hashlib,time,tarfile,contextlib,io,numpy as np
from tools.v7.mot17_eval_v7 import load_mot17_eval
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase4';start=time.monotonic()
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items())
me=load_mot17_eval();old=d/'phase1/runs';c2root=d/'phase1/C2_full_runs';seq=me.SEQS;keys=['HOTA','DetA','AssA','MOTA','IDF1','FP','FN','IDS'];seeds=[42,1,2,3,4];rows=[];missing=[]
def atomic(f,q):
 tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(q,indent=2,default=float)+'\n');os.replace(tmp,f)
def save():atomic(p/'multiplicity_seeds.json',{'protocol':'Paired sequence resamples: exactly 10000 ordered draws per seed using numpy default_rng; pooled sufficient-statistic recombination equivalent to TrackEval/motmetrics, validated against original seed42 endpoints. HOTA primary Holm within calib_boot 14, main table 9, C2 18 same and 18 LOSO separately plus joint 36 sensitivity, UAVDT two detector comparisons. Also per-metric Holm for each family. Two-sided empirical p=min(1,2*min(tails)); zero means zero observed tail events, not exact population p=0. Reliable = 95% CI excludes zero (direction preserved); Holm significance separately alpha=.05. External rows missing raw statistics: historical seed42 only, not fabricated.','rows':rows,'missing':missing,'wall_seconds':time.monotonic()-start})
def data(root,name):
 with contextlib.redirect_stdout(io.StringIO()):q=me.evaluate(root,name)
 return [q[s] for s in seq]
def pooled(arr,idx,uav=False):
 # Ordered summation of sufficient statistics, not averaging per-sequence metrics.
 def sumfield(section,k):
  x=np.asarray([s[section][k] for s in arr]);return np.add.accumulate(x[idx],axis=1)[:,-1]
 sec='hota' if uav else 'HOTA'
 tp=sumfield(sec,'HOTA_TP');fn=sumfield(sec,'HOTA_FN');fp=sumfield(sec,'HOTA_FP')
 x=np.asarray([s[sec]['AssA']*s[sec]['HOTA_TP'] for s in arr]);aa=np.add.accumulate(x[idx],axis=1)[:,-1]/np.maximum(1.,tp)
 da=tp/np.maximum(1,tp+fn+fp)
 out=dict(HOTA=100*np.sqrt(da*aa).mean(1),DetA=100*da.mean(1),AssA=100*aa.mean(1))
 if uav:
  miss=sumfield('counts','num_misses');false=sumfield('counts','num_false_positives');ids=sumfield('counts','num_switches');gt=sumfield('counts','num_objects')
  out.update(MOTA=100*(1-(miss+false+ids)/gt),IDF1=100*2*sumfield('counts','idtp')/np.maximum(1,2*sumfield('counts','idtp')+sumfield('counts','idfp')+sumfield('counts','idfn')),FP=false,FN=miss,IDS=ids)
 else:
  ct=sumfield('CLEAR','CLR_TP');miss=sumfield('CLEAR','CLR_FN');false=sumfield('CLEAR','CLR_FP');ids=sumfield('CLEAR','IDSW');it=sumfield('Identity','IDTP')
  out.update(MOTA=100*((ct-false-ids)/np.maximum(1.,ct+miss)),IDF1=100*(it/np.maximum(1.,it+.5*sumfield('Identity','IDFP')+.5*sumfield('Identity','IDFN'))),FP=false,FN=miss,IDS=ids)
 return out
def reliability(x):return 'positive' if x['ci_lo']>0 else 'negative' if x['ci_hi']<0 else 'not_reliable'
def pval(x):return min(1.,2*min(x['p_le0'],x['p_ge0']))
def compute(family,name,A,B,ref=None,uav=False):
 t=time.monotonic();n=len(A);assert n==len(B);pa=pooled(A,np.arange(n)[None,:],uav);pb=pooled(B,np.arange(n)[None,:],uav);boots={}
 for seed in seeds:
  rng=np.random.default_rng(seed);idx=rng.integers(0,n,(10000,n));a=pooled(A,idx,uav);b=pooled(B,idx,uav)
  out={}
  for k in keys:
   x=b[k]-a[k];lo,hi=np.percentile(x,[2.5,97.5]);out[k]={'diff':float(pb[k][0]-pa[k][0]),'ci_lo':float(lo),'ci_hi':float(hi),'p_le0':float(np.mean(x<=0)),'p_ge0':float(np.mean(x>=0))}
  boots[str(seed)]=out
 q={'family':family,'name':name,'status':'PASS','seeds':boots,'seed42_reference':ref,'max_endpoint_change':{},'reliability_changes':[]}
 if ref:
  diffs=[]
  for k,v in ref.items():
   if k not in keys:continue
   for field in ['diff','ci_lo','ci_hi','p_le0','p_ge0']:
    if field in v:
     delta=abs(boots['42'][k][field]-v[field]);tol=5.1e-4 if family=='main' else 1e-8
     if delta>tol:diffs.append({'metric':k,'field':field,'reference':v[field],'obtained':boots['42'][k][field]})
  q['seed42_reference_differences']=diffs
  if diffs:q['status']='REFERENCE_MISMATCH'
 for k in keys:
  base=boots['42'][k];q['max_endpoint_change'][k]=max(abs(boots[str(seed)][k][end]-base[end]) for seed in seeds[1:] for end in ('ci_lo','ci_hi'))
  for seed in seeds[1:]:
   if reliability(boots[str(seed)][k])!=reliability(base):q['reliability_changes'].append({'metric':k,'seed':seed,'seed42':reliability(base),'new':reliability(boots[str(seed)][k])})
 q['seconds']=time.monotonic()-t;rows.append(q);save();print(family,name,q['status'],'max',q['max_endpoint_change'],'changes',q['reliability_changes'],flush=True)
 return q
cal=json.loads((r/'research/final/paper2_calib_boot/calib_boot.json').read_text())
for c in cal['conditions']:compute('calib_boot',c['host']+'/'+c['transform'],data(old,c['native_run']),data(old,c['v7f_run']),c['bootstrap'])
main=json.loads((r/'research/final/V7_MAIN_RESULTS.json').read_text());c2=json.loads((d/'phase1/C2_full.json').read_text())
# Use exact local SparseTrack track archive, only whitelisted val-half sequence names.
sp=p/'sparse_main_runs/MOT17-val';allowed={f'{arm}/data/{s}.txt' for arm in ['ST7_BASELINE_ci','ST7_V7f'] for s in seq}
with tarfile.open(r/'research/final/sparsetrack_v7f/tracks.tar.gz') as tar:
 for name in sorted(allowed):
  f=sp/name;f.parent.mkdir(parents=True,exist_ok=True);assert not f.exists();f.write_bytes(tar.extractfile(name).read())
compute('main','SparseTrack',data(sp.parent,'ST7_BASELINE_ci'),data(sp.parent,'ST7_V7f'),main['sparsetrack']['bootstrap_V7f_minus_reproduction'])
for name,v in main['per_sequence'].items():
 if name.startswith('BoostTrack'):
  a='QM_boost_BASELINE';b='QM_boost_V7f_identity_reference'
  if name.endswith('_gbi'):a+='_post_gbi';b+='_post_gbi'
  A,B=data(c2root,a),data(c2root,b)
 else:A,B=data(old,v['base']),data(old,v['v7f'])
 # Gate against stored per-sequence main data on the four historical metrics.
 for i,s in enumerate(seq):
  for arr,k in [(A,'base'),(B,'v7f')]:
   got=me.combine([arr[i]]);assert all(abs(got[m]-val)<.001 for m,val in v['per_seq'][s][k].items())
 compute('main',name,A,B)
external=json.loads((r/'research/final/V7_EXTERNAL_RESULTS.json').read_text())
for name,v in external['results'].items():
 q={'family':'main','name':name,'status':'HISTORICAL_ONLY','seeds':{'42':v['bootstrap_10k_seed42']},'reason':'No verified raw per-sequence sufficient statistics for this external host in local revision inputs; rounded per-seq metrics do not reconstruct pooled HOTA/AssA/IDF1.'}
 rows.append(q);missing.append(name+' seeds 1–4 (original per-sequence sufficient statistics required)');save()
for c in c2['conditions']:
 label=c['host'];tf=c['transform']
 if tf=='identity':
  name=c2['controls'][label]['scl']['name'];ar=c2root if label=='BoostTrack online' else old
 else:
  ref=next(x for x in cal['conditions'] if x['host']==label and x['transform']==tf);name=ref['v7f_run'];ar=old
 A=data(ar,name)
 for variant,v in c['variants'].items():compute('C2_'+variant,label+'/'+tf,A,data(c2root,v['name']),v['paired_qm_minus_scl'])
# Use accepted exact E56 sufficient statistics, not another tracking replay.
os.environ['ACMOT_UAVDT_VIEW']=str(d/'phase3/local_view')
from tools.v7 import dev,bootstrap
dev.out_dir=lambda split:d/'phase3/runs'/split
gate=json.loads((d/'phase3/E56_REPLAY_GATE.json').read_text());assert gate['status'].startswith('PASS')
for det in ['yolov8','rtdetr']:
 A=bootstrap.cells('uavdt','NATIVE',[det],'internal');B=bootstrap.cells('uavdt','V7f',[det],'internal')
 ref=dict(gate['bootstrap']['per_det'][det],**gate['accepted'][det]['paired'])
 compute('UAVDT',det,A,B,ref,True)
# Holm, per metric and seed: entire family must be known. Include seed42 historical external rows.
def holm(group,seed,metric):
 pairs=sorted([(pval(x['seeds'][str(seed)][metric]),x['name']) for x in group],key=lambda x:(x[0],x[1]))
 m=len(pairs);prev=0.;o={}
 for i,(pv,n) in enumerate(pairs):
  adj=min(1.,max(prev,(m-i)*pv));prev=adj;o[n]={'raw_p':pv,'holm_p':adj,'significant':adj<.05}
 return o
families={f:[x for x in rows if x['family']==f] for f in ['calib_boot','main','C2_same','C2_loso','UAVDT']};families['C2_joint']=[dict(x,name=x['family']+'/'+x['name']) for x in rows if x['family'].startswith('C2_')]
result={}
for family,group in families.items():
 result[family]={'size':len(group),'holm':{},'max_endpoint_change':{},'reliability_changes':[],'holm_label_changes':[]}
 q=result[family]
 for seed in seeds:
  if not all(str(seed) in x['seeds'] for x in group):continue
  q['holm'][str(seed)]={k:holm(group,seed,k) for k in keys}
 for k in keys:
  available=[(x['max_endpoint_change'][k],x['name']) for x in group if 'max_endpoint_change' in x]
  q['max_endpoint_change'][k]=dict(zip(['value','cell'],max(available))) if available else None
  for x in group:
   q['reliability_changes']+= [dict(a,cell=x['name']) for a in x.get('reliability_changes',[]) if a['metric']==k]
  for seed in seeds[1:]:
   if str(seed) not in q['holm']:continue
   for name,a in q['holm']['42'][k].items():
    b=q['holm'][str(seed)][k][name]
    if a['significant']!=b['significant']:q['holm_label_changes'].append({'metric':k,'seed':seed,'cell':name,'seed42':a['significant'],'new':b['significant']})
 print('FAMILY',family,'n',q['size'],'HOTA max',q['max_endpoint_change']['HOTA'],'CI flips',q['reliability_changes'],'Holm flips',q['holm_label_changes'],flush=True)
save();atomic(p/'holm_family_summary.json',result)
assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());print('SEEDS COMPLETE',len(rows),'LOCK',len(lock),'seconds',time.monotonic()-start,flush=True)
