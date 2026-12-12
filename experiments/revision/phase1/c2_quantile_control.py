import os,sys,pathlib,json,time,collections,hashlib,importlib.util,numpy as np
from tools.v7.mot17_eval_v7 import load_mot17_eval
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase1';e=pathlib.Path(os.environ['ACMOT_EXT'])
t=time.monotonic()
l=json.loads((d/'LOCK_BEFORE.json').read_text());assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in l['actual'].items())
spec=importlib.util.spec_from_file_location('motrunner',r/'tools/v7/external/mot17_bytetrack_v7.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text());original=m.load_stream('st',ann);mapped={};history=collections.deque(maxlen=10);cold=0
for im in ann['images']:
 if im['frame_id']==1:history.clear()
 f=im['file_name'];a=original[f].copy();s=a[:,4].copy();x=.5*np.clip(s,1e-6,1-1e-6)
 if history and sum(len(q[0]) for q in history):
  xs=np.sort(np.concatenate([q[0] for q in history]));ys=np.sort(np.concatenate([q[1] for q in history]))
  # Equal empirical quantile mapping with tie-midrank; linear interpolation and clipped tails.
  ux,idx,cnt=np.unique(xs,return_index=True,return_counts=True)
  ranks=idx+(cnt-1)/2
  ymid=np.interp(ranks,np.arange(len(ys)),ys)
  a[:,4]=np.interp(x,ux,ymid)
 else:a[:,4]=x;cold+=1
 assert np.array_equal(a[:,:4],original[f][:,:4])
 mapped[f]=a;history.append((x,s))
m.load_stream=lambda stream,ann: mapped
me=load_mot17_eval();cal=json.loads((p/'calib_gates.json').read_text());rows=[]
for host,pre,label in [('official','BY_official','ByteTrack (official setting)'),('ocsort','OC','OC-SORT')]:
 st=time.monotonic();name=f'{pre}_st_QUANTILE_scale05';root=p/'C2_runs'
 sys.argv=['audit','--system','BASELINE','--stream','st','--host',host,'--name',name,'--root',str(root)]
 m.main();metrics=me.table(root,[name])[name]
 c=next(x for x in cal['conditions'] if x['host']==label and x['transform']=='scale05')
 arms={a['name']:a['obtained']['pooled'] for a in c['arms']}
 rows.append({'host':host,'halved_host':arms[f'{pre}_st_NATIVE_t_scale05'],'halved_scl':arms[f'{pre}_st_V7f_t_scale05'],'quantile':metrics,'wall_seconds':time.monotonic()-st})
 print('C2',host,'host',arms[f'{pre}_st_NATIVE_t_scale05']['HOTA'],'quantile',metrics['pooled']['HOTA'],'SCL',arms[f'{pre}_st_V7f_t_scale05']['HOTA'],flush=True)
 (p/'C2_quantile_control.json').write_text(json.dumps({'protocol':'W=10 preceding frames, sequence reset, paired unlabelled original-score history; empirical quantile mapping of halved scores using tie midranks, linear interpolation and clipping tails. First frame passes halved scores unchanged. No label use in mapping; boxes, candidate order and native host settings unchanged. This control has access to clean reference scores; not a blind deployment method.','cold_frames':cold,'conditions':rows,'wall_seconds':time.monotonic()-t},indent=2)+'\n')
print('C2 completed',time.monotonic()-t,flush=True)
