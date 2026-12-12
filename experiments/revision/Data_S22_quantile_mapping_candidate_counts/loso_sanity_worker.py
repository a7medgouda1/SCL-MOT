import os,sys,pathlib,json,pickle,collections,importlib.util,numpy as np
r=pathlib.Path(os.environ['ACMOT_ROOT']);e=pathlib.Path(os.environ['ACMOT_EXT']);p=r/'research/final/revision_tvc_2026_12/phase1'
host,variant,name=sys.argv[1:4];boost=host=='boost'
script=r/'tools/v7/external'/('boosttrack_v7.py' if boost else 'mot17_bytetrack_v7.py')
spec=importlib.util.spec_from_file_location('runner',script);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text());ims=ann['images'];seq=lambda im:im['file_name'].split('/')[0]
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
original={key(im):array(im) for im in ims};seqs=sorted(set(map(seq,ims)));assert len(seqs)==7
refs={s:np.sort(np.concatenate([original[key(im)][:,4] for im in ims if seq(im)!=s])) for s in seqs}
refmembers={s:sorted(set(seq(im) for im in ims if seq(im)!=s)) for s in seqs}
assert all(len(v)==6 and k not in v for k,v in refmembers.items())
threshold=.25 if host=='ultra' else .6
gt=collections.Counter(a['image_id'] for a in ann['annotations'] if a['category_id']==1 and a.get('conf',1)>0)
counts={s:dict(frames=0,before=0,after=0,gt=0,candidates=0,cold=0) for s in seqs}
history=collections.deque(maxlen=10 if variant=='rolling' else None);mapped={}
for im in ims:
 if im['frame_id']==1:history.clear()
 f=key(im);s=seq(im);a=original[f].copy();x=a[:,4].copy();row=counts[s]
 if history and sum(map(len,history)):
  xs=np.sort(np.concatenate(history));ys=refs[s];ux,idx,cnt=np.unique(xs,return_index=True,return_counts=True);ranks=idx+(cnt-1)/2
  ymid=np.interp(ranks*(len(ys)-1)/max(1,len(xs)-1),np.arange(len(ys)),ys)
  a[:,4]=np.interp(x,ux,ymid)
 else:row['cold']+=1
 assert np.array_equal(a[:,:4],original[f][:,:4])
 row['frames']+=1;row['before']+=int((x>=threshold).sum());row['after']+=int((a[:,4]>=threshold).sum());row['gt']+=gt[im['id']];row['candidates']+=len(a)
 mapped[f]=a;history.append(x)
for s,row in counts.items():
 for k in ('before','after','gt','candidates'):row['mean_'+k]=row[k]/row['frames']
 row['reference_candidate_count']=len(refs[s]);row['reference_sequences']=refmembers[s]
out=p/'LOSO_sanity_runs';out.mkdir(exist_ok=True)
(p/f'LOSO_sanity_{host}_{variant}_counts.json').write_text(json.dumps({'host':host,'variant':variant,'assoc_threshold':threshold,'counts':counts},indent=2)+'\n')
if variant=='rolling':
 # Recompute original mapping, no tracking rerun required. Counts only.
 print('ROLLING COUNTS',host,flush=True);sys.exit(0)
if boost:
 old=pickle.load
 def load(f,*a,**kw):
  if str(getattr(f,'name','')).endswith('/det_bytetrack_ablation.pkl'):return mapped
  return old(f,*a,**kw)
 pickle.load=load
 sys.argv=['qm','--system','BASELINE','--name',name,'--root',str(out),'--pixel-free']
else:
 m.load_stream=lambda stream,ann:mapped
 sys.argv=['qm','--system','BASELINE','--stream','st','--host',host,'--name',name,'--root',str(out)]
m.main()
