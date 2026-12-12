import os,sys,pathlib,json,time,collections,hashlib,importlib.util,contextlib,io,numpy as np
from tools.v7.mot17_eval_v7 import load_mot17_eval
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase1';e=pathlib.Path(os.environ['ACMOT_EXT'])
t=time.monotonic();l=json.loads((d/'LOCK_BEFORE.json').read_text());assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in l['actual'].items())
spec=importlib.util.spec_from_file_location('motrunner',r/'tools/v7/external/mot17_bytetrack_v7.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text());original=m.load_stream('st',ann)
seq=lambda x:x['file_name'].split('/')[0];counts=collections.Counter(seq(x) for x in ann['images']);shifts={s:n//2+1 for s,n in counts.items()}
modified={im['file_name']:original[im['file_name']][original[im['file_name']][:,4]>=(.2 if im['frame_id']>=shifts[seq(im)] else .01)].copy() for im in ann['images']}
# ST published floor .01; first half must be identical.
removed=sum(len(original[im['file_name']])-len(modified[im['file_name']]) for im in ann['images'] if im['frame_id']<shifts[seq(im)]);print('First-half candidates below explicit .01 floor:',removed,flush=True)
m.load_stream=lambda stream,ann:modified
me=load_mot17_eval();rows=[];root=p/'C3_floor_runs'
def save():
 (p/'C3_floor_switch.json').write_text(json.dumps({'protocol':'ST emission floor .01 before midpoint; .2 from floor(N/2)+1, no change to retained scores; count all clean/noisy transitions after shift, lag first transition relative to shift; no-switch lag null.','original_first_half_candidates_below_0.01':removed,'conditions':rows,'wall_seconds':time.monotonic()-t},indent=2)+'\n')
for host,pre in [('official','BY_official'),('ocsort','OC'),('ultra','BY_ultra')]:
 st=time.monotonic();name=f'{pre}_st_V7f_mid_floor02';sys.argv=['audit','--system','V7f','--stream','st','--host',host,'--name',name,'--root',str(root)]
 m.main();a=json.loads((root/'MOT17-val'/name/'per_frame.json').read_text())['audit'];b=json.loads((p/'runs/MOT17-val'/f'{pre}_st_V7f'/'per_frame.json').read_text())['audit'];per={}
 for s,shift in shifts.items():
  x=[q for q in a if q['seq']==s];y=[q for q in b if q['seq']==s];sw=[{'frame':x[i]['frame'],'from':x[i-1]['regime'],'to':x[i]['regime'],'lag':x[i]['frame']-shift} for i in range(shift-1,len(x)) if x[i-1]['regime']!=x[i]['regime'] and {x[i-1]['regime'],x[i]['regime']}=={'clean','noisy'}]
  per[s]={'shift_frame':shift,'pre_shift_log_identical_to_unfiltered_reference':x[:shift-1]==y[:shift-1],'mode_before':x[shift-2]['regime'],'switches':sw,'switch_count':len(sw),'first_lag':sw[0]['lag'] if sw else None,'after_counts':dict(collections.Counter(q['regime'] for q in x[shift-1:]))}
 with contextlib.redirect_stdout(io.StringIO()):metrics=me.table(root,[name])[name]
 rows.append({'host':host,'per_sequence':per,'total_switches':sum(q['switch_count'] for q in per.values()),'metrics':metrics,'seconds':time.monotonic()-st});save();print(host,rows[-1]['total_switches'],[(s,q['first_lag']) for s,q in per.items()],flush=True)
print('C3 FLOOR DONE',time.monotonic()-t,flush=True)
