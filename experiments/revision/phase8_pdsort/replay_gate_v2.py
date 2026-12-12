import os,sys,pathlib,json,hashlib,runpy,subprocess
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase8_pdsort';e=pathlib.Path(os.environ['ACMOT_EXT'])
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual']
def check():
 assert len(lock)==12 and all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());return '12/12'
check()
manifest=json.loads((p/'RESTORE_MANIFEST.json').read_text())
assert all(hashlib.sha256((e/'PD_SORT'/n).read_bytes()).hexdigest()==h for n,h in manifest['files'].items())
sys.path.insert(0,str(r));sys.path.insert(0,os.environ['ACMOT_TRACKEVAL'])
from tools.v7.mot17_eval_v7 import load_mot17_eval
me=load_mot17_eval()
ref=json.loads((r/'research/final/V7_EXTERNAL_RESULTS.json').read_text())['results']['PD-SORT (IEEE TCE 2025)']
out=p/'replay_v2';results={}
for name,system,key in [('PD_BASELINE','BASELINE','reproduction'),('PD_V7f','V7f','with_v7f')]:
 try:
  sys.argv=['pdsort_v7.py','--system',system,'--name',name,'--root',str(out)]
  runpy.run_path(str(r/'tools/v7/external/pdsort_v7.py'),run_name='__main__')
  t=me.table(out,[name])[name]; diffs=[]
  for loc,actual,expected in [('pooled',t['pooled'],ref[key])]+[(seq,t['per_seq'][seq],ref['per_seq'][seq][key]) for seq in me.SEQS]:
   for k,v in expected.items():
    if round(actual[k],3)!=v:diffs.append({'sequence':loc,'metric':k,'actual':actual[k],'expected':v})
  results[name]={'status':'PASS' if not diffs else 'FAIL','values':t,'mismatches':diffs,'lock':check()}
 except BaseException as ex:
  results[name]={'status':'BLOCKED','error':repr(ex),'lock':check()}
  (p/'PD_REPLAY_GATE_V2.json').write_text(json.dumps(results,indent=2));raise
 (p/'PD_REPLAY_GATE_V2.json').write_text(json.dumps(results,indent=2))
 print(name,results[name]['status'],t['pooled'],'mismatches',len(diffs),flush=True)
 if diffs:raise SystemExit('STOP: historical gate mismatch')
print('GATE PASS both arms all historical metrics and sequences at stored precision',check(),flush=True)
