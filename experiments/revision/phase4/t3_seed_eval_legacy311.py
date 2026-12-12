import os,sys,pathlib,json,hashlib,ast,contextlib,io,pickle,numpy as np
from tools.v7.mot17_eval_v7 import load_mot17_eval
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase4';out=p/'T3_replay_runs'
status=p/'pdsort_hybridsort_seed_status.json';q=json.loads(status.read_text());ref=json.loads((r/'research/final/V7_EXTERNAL_RESULTS.json').read_text())['results'];me=load_mot17_eval()
src=ast.parse((p/'multiplicity_seeds.py').read_text());fn=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='pooled');exec(compile(ast.Module(body=[fn],type_ignores=[]),'verified_pool_function','exec'))
keys=['HOTA','DetA','AssA','MOTA','IDF1','FP','FN','IDS'];q.setdefault('reproductions',{})
for label,prefix in [('PD-SORT (IEEE TCE 2025)','PD'),('Hybrid-SORT (AAAI 2024)','HS311')]:
 names=[prefix+'_BASELINE',prefix+'_V7f'];row={'status':'BLOCKED','arms':{}}
 try:
  seq=list(me.SEQS);A=[]
  for name,arm in zip(names,['reproduction','with_v7f']):
   assert len(list((out/'MOT17-val'/name/'data').glob('*.txt')))==7
   with contextlib.redirect_stdout(io.StringIO()):z=me.evaluate(out,name)
   f=out/'MOT17-val'/name/'trackeval_per_seq.pkl'
   if not f.exists():
    with f.open('xb') as stream:pickle.dump(z,stream)
   arr=[z[s] for s in seq];got=me.combine(arr);A.append(arr)
   dif={k:{'historical':v,'obtained':got[k]} for k,v in ref[label][arm].items() if k in got and round(float(got[k]),3)!=round(float(v),3)}
   row['arms'][arm]={'pooled':got,'historical_differences_at_3dp':dif,'sufficient_stats':str(f.relative_to(d))}
  if any(v['historical_differences_at_3dp'] for v in row['arms'].values()):row['status']='REFERENCE_MISMATCH'
  else:
   n=len(seq);a,b=A;pa=pooled(a,np.arange(n)[None,:]);pb=pooled(b,np.arange(n)[None,:]);boots={}
   for seed in (42,1,2,3,4):
    idx=np.random.default_rng(seed).integers(0,n,(10000,n));aa,bb=pooled(a,idx),pooled(b,idx);m={}
    for k in keys:
     x=bb[k]-aa[k];lo,hi=np.percentile(x,[2.5,97.5]);m[k]={'diff':float(pb[k][0]-pa[k][0]),'ci_lo':float(lo),'ci_hi':float(hi),'p_le0':float((x<=0).mean()),'p_ge0':float((x>=0).mean())}
    boots[str(seed)]=m
   differences=[]
   for k,v in ref[label]['bootstrap_10k_seed42'].items():
    for f,val in v.items():
     if f not in boots['42'][k]:continue
     if abs(val-boots['42'][k][f])>0.00051:differences.append((k,f,val,boots['42'][k][f]))
   row['historical_seed42_differences']=differences
   row['seeds']=boots;row['status']='PASS' if not differences else 'SEED42_REFERENCE_MISMATCH'
 except Exception as e:row['error']=repr(e)
 q['reproductions'][label]=row;status.write_text(json.dumps(q,indent=2,default=float)+'\n');print(label,row['status'],json.dumps(row.get('arms'))[:1400],row.get('error',''),flush=True)
l=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==v for n,v in l.items());q['lock_count']=len(l);q['status']='PASS' if all(x['status']=='PASS' for x in q['reproductions'].values()) else 'PARTIAL_OR_BLOCKED';status.write_text(json.dumps(q,indent=2,default=float)+'\n');print('T3 STATUS',q['status'],'LOCK',len(l))
