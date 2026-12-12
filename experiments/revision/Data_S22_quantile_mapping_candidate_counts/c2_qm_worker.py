import os,sys,pathlib,json,pickle,collections,importlib.util,numpy as np
r=pathlib.Path(os.environ['ACMOT_ROOT']);e=pathlib.Path(os.environ['ACMOT_EXT']);p=r/'research/final/revision_tvc_2026_12/phase1'
host,tf,variant,name=sys.argv[1:5];boost=host=='boost'
script=r/'tools/v7/external'/('boosttrack_v7.py' if boost else 'mot17_bytetrack_v7.py')
spec=importlib.util.spec_from_file_location('runner',script);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text())
ims=ann['images'];seq=lambda im:im['file_name'].split('/')[0]
if boost:
 cache=pickle.load(open(e/'BoostTrack/cache/det_bytetrack_ablation.pkl','rb'))
 def key(im):return f'{seq(im)}:{int(im["frame_id"])}'
 def array(im):
  a=cache[key(im)];a=a.cpu().numpy() if hasattr(a,'cpu') else np.asarray(a)
  return np.asarray(a,np.float32).reshape(-1,a.shape[-1] if a.ndim==2 else 5).copy()
else:
 raw=m.load_stream('st',ann)
 def key(im):return im['file_name']
 def array(im):return raw[key(im)].copy()
original={key(im):array(im) for im in ims}
def shifted(a):
 s=a[:,4].copy()
 if tf=='identity':return s
 if boost:return np.asarray(m.TRANSFORMS[tf](np.clip(s.astype(np.float64),1e-6,1-1e-6)),np.float32)
 return m.TRANSFORMS[tf](np.clip(s,1e-6,1-1e-6))
refs={}
if variant=='loso':
 for s in sorted(set(map(seq,ims))):
  refs[s]=np.sort(np.concatenate([original[key(im)][:,4] for im in ims if seq(im)!=s]))
history=collections.deque(maxlen=10);mapped={};cold=0;total=0
for im in ims:
 if im['frame_id']==1:history.clear()
 f=key(im);a=original[f].copy();s=a[:,4].copy();x=shifted(a)
 if history and sum(len(q[0]) for q in history):
  xs=np.sort(np.concatenate([q[0] for q in history]))
  ys=np.sort(np.concatenate([q[1] for q in history])) if variant=='same' else refs[seq(im)]
  ux,idx,cnt=np.unique(xs,return_index=True,return_counts=True)
  ranks=idx+(cnt-1)/2
  ymid=np.interp(ranks if variant=='same' else ranks*(len(ys)-1)/max(1,len(xs)-1),np.arange(len(ys)),ys)
  a[:,4]=np.interp(x,ux,ymid)
 else:a[:,4]=x;cold+=1
 assert np.array_equal(a[:,:4],original[f][:,:4])
 if a.shape[1]>5:assert np.array_equal(a[:,5:],original[f][:,5:])
 mapped[f]=a;history.append((x,s));total+=len(a)
if boost:
 # Only substitute this one already-local input cache, with its original shape/float32 semantics.
 old=pickle.load
 def load(f,*a,**kw):
  if str(getattr(f,'name','')).endswith('/det_bytetrack_ablation.pkl'):return mapped
  return old(f,*a,**kw)
 pickle.load=load
 sys.argv=['qm','--system','BASELINE','--name',name,'--root',str(p/'C2_full_runs'),'--pixel-free']
else:
 m.load_stream=lambda stream,ann:mapped
 sys.argv=['qm','--system','BASELINE','--stream','st','--host',host,'--name',name,'--root',str(p/'C2_full_runs')]
m.main()
print('QM_WORKER',host,tf,variant,'cold',cold,'candidates',total,flush=True)
