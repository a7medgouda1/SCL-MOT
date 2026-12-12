import os,sys,time,json,subprocess,pathlib,traceback
r=pathlib.Path(os.environ['ACMOT_ROOT']); d=r/'research/final/revision_tvc_2026_12'; p=d/'phase1'; root=p/'runs'; name='BY_official_st_BASELINE'
t=time.monotonic(); result={'name':name,'status':'NOT RUN'}
try:
    ref=json.loads((r/'research/final/V7_DEV_RESULTS.json').read_text())['mot17_bytetrack_ocsort_c1'][name]
    main=json.loads((r/'research/final/V7_MAIN_RESULTS.json').read_text())['per_sequence']['ByteTrack_st']['per_seq']
    result['expected']=ref
    cmd=[sys.executable,'-B',str(p/'namespace_wrapper.py'),str(r/'tools/v7/external/mot17_bytetrack_v7.py'),'--system','BASELINE','--stream','st','--host','official','--name',name,'--root',str(root)]
    result['command']=cmd
    start=time.monotonic()
    with (p/'first_run.log').open('w') as out:
        cp=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,cwd=p,timeout=240)
    result['tracking_seconds']=time.monotonic()-start; result['exit_code']=cp.returncode
    if cp.returncode: raise RuntimeError('Original runner returned nonzero; see first_run.log')
    sys.path.insert(0,str(r))
    from tools.v7.mot17_eval_v7 import load_mot17_eval
    start=time.monotonic(); me=load_mot17_eval(); table=me.table(root,[name])[name]
    result['eval_seconds']=time.monotonic()-start; result['obtained']=table
    def equal3(a,b): return round(float(a),3)==round(float(b),3)
    result['pooled_diff']={k:{'expected':v,'obtained':table['pooled'].get(k)} for k,v in ref.items() if not equal3(v,table['pooled'][k])}
    result['per_sequence_diff']={s:{k:{'expected':v,'obtained':table['per_seq'][s][k]} for k,v in q['base'].items() if not equal3(v,table['per_seq'][s][k])} for s,q in main.items()}
    result['per_sequence_diff']={s:v for s,v in result['per_sequence_diff'].items() if v}
    result['per_sequence_exact']=all(table['per_seq'][s][k]==v for s,q in main.items() for k,v in q['base'].items())
    result['status']='PASS' if not result['pooled_diff'] and not result['per_sequence_diff'] else 'FAIL'
except Exception as exc:
    result['status']='BLOCKED'; result['error']=str(exc); result['traceback']=traceback.format_exc()
finally:
    result['wall_seconds']=time.monotonic()-t
    (p/'first_gate.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
