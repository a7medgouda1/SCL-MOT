import os,sys,time,json,subprocess,pathlib,traceback
r=pathlib.Path(os.environ['ACMOT_ROOT']); p=r/'research/final/revision_tvc_2026_12/phase1'; root=p/'runs'
ref=json.loads((r/'research/final/V7_DEV_RESULTS.json').read_text())['mot17_bytetrack_ocsort_c1']
main=json.loads((r/'research/final/V7_MAIN_RESULTS.json').read_text())['per_sequence']
from tools.v7.mot17_eval_v7 import load_mot17_eval
me=load_mot17_eval()
results=[json.loads((p/'first_gate.json').read_text())]
def save():
    (p/'matrix_gates.json').write_text(json.dumps(results,indent=2)+'\n')
def same(a,b):return round(float(a),3)==round(float(b),3)
for host,prefix,mainprefix in [('official','BY_official','ByteTrack'),('ocsort','OC','OC-SORT'),('ultra','BY_ultra',None)]:
 for stream in ['st','bt']:
  for arm in ['BASELINE','V7f']:
   name=f'{prefix}_{stream}_{arm}'
   if name==results[0]['name']:continue
   t=time.monotonic(); result={'name':name,'expected':ref[name]}
   try:
    cmd=[sys.executable,'-B',str(p/'namespace_wrapper.py'),str(r/'tools/v7/external/mot17_bytetrack_v7.py'),'--system',arm,'--stream',stream,'--host',host,'--name',name,'--root',str(root)]
    result['command']=cmd; start=time.monotonic()
    with (p/(name+'.log')).open('w') as out:
     cp=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,cwd=p,timeout=240)
    result['tracking_seconds']=time.monotonic()-start;result['exit_code']=cp.returncode
    if cp.returncode:raise RuntimeError('Runner error; see '+name+'.log')
    start=time.monotonic(); table=me.table(root,[name])[name];result['eval_seconds']=time.monotonic()-start;result['obtained']=table
    result['pooled_diff']={k:{'expected':v,'obtained':table['pooled'][k]} for k,v in ref[name].items() if not same(v,table['pooled'][k])}
    result['per_sequence_diff']={}
    if mainprefix:
     seqref=main[f'{mainprefix}_{stream}']['per_seq']; a='base' if arm=='BASELINE' else 'v7f'
     result['per_sequence_diff']={s:{k:{'expected':v,'obtained':table['per_seq'][s][k]} for k,v in q[a].items() if not same(v,table['per_seq'][s][k])} for s,q in seqref.items()}
     result['per_sequence_diff']={s:v for s,v in result['per_sequence_diff'].items() if v}
     result['per_sequence_exact']=all(table['per_seq'][s][k]==v for s,q in seqref.items() for k,v in q[a].items())
    else:result['per_sequence_reference']='ABSENT in V7_MAIN_RESULTS.json; no comparison possible'
    result['status']='FAIL' if result['pooled_diff'] or result['per_sequence_diff'] or (mainprefix and not result['per_sequence_exact']) else ('PASS' if mainprefix else 'POOLED PASS; PER-SEQUENCE UNVERIFIED')
   except Exception as exc:
    result['status']='BLOCKED';result['error']=str(exc);result['traceback']=traceback.format_exc()
   result['wall_seconds']=time.monotonic()-t;results.append(result);save()
   print(name,result['status'],round(result['wall_seconds'],2),result.get('pooled_diff'),result.get('per_sequence_diff'),flush=True)
   if result['status'] in ('FAIL','BLOCKED'):sys.exit(1)
print('Matrix finished; inspect missing per-sequence references before declaring gate pass',flush=True)
