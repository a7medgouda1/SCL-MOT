import pathlib,os,json,time,collections,numpy as np,importlib.util
from scipy.optimize import linear_sum_assignment
from acmot_v7 import logit,iou_matrix
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase1';e=pathlib.Path(os.environ['ACMOT_EXT']);root=p/'runs/MOT17-val'
spec=importlib.util.spec_from_file_location('motrunner',r/'tools/v7/external/mot17_bytetrack_v7.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text());ims=ann['images']
gt=collections.defaultdict(list)
for a in ann['annotations']:
 if a['category_id']==1 and a.get('conf',1)>0:
  x,y,w,h=a['bbox'];gt[a['image_id']].append([x,y,x+w,y+h])
def logs(name):
 v=json.loads((root/name/'per_frame.json').read_text());return v['audit'] if isinstance(v,dict) else v
def labels(raw,log):
 if 't1' not in log:return None
 l=logit(raw);return np.where(l<log['t1'],0,np.where(l<log['t2'],1,2))
def scored(d,tf):
 return d if tf is None else m.TRANSFORMS[tf](np.clip(d,1e-6,1-1e-6))
def save(name,obj): (p/name).write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n')
start=time.monotonic();out=[];prec=[]
for stream in ('st','bt'):
 dets=m.load_stream(stream,ann)
 hits={}
 for im in ims:
  a=dets[im['file_name']];g=np.asarray(gt[im['id']]).reshape(-1,4);h=np.zeros(len(a),bool)
  if len(a) and len(g):
   mat=iou_matrix(a[:,:4],g);i,j=linear_sum_assignment(-np.where(mat>=.5,1+mat,0));h[i[mat[i,j]>=.5]]=True
  hits[im['id']]=h
 for host,pre in [('official','BY_official'),('ultra','BY_ultra'),('ocsort','OC')]:
  base=logs(f'{pre}_{stream}_V7f'); assert len(base)==len(ims)
  for tf in ([None,'scale05','pow3','temp2','temp05'] if stream=='st' else [None]):
   name=f'{pre}_{stream}_V7f'+('_t_'+tf if tf else '')
   a=logs(name);assert len(a)==len(ims)
   n=np.zeros(3,int);tp=np.zeros(3,int);modes=collections.Counter();changes=collections.Counter();cm=np.zeros((3,3),int); mode_same=mode_n=0; cold_frames=0; seqs=collections.defaultdict(lambda:{'same':0,'n':0,'mode_same':0,'frames':0})
   for im,b,c in zip(ims,base,a):
    seq=im['file_name'].split('/')[0];assert c['seq']==seq and c['frame']==im['frame_id']; raw=dets[im['file_name']][:,4]
    x=labels(raw,b);y=labels(scored(raw,tf),c)
    modes[c['regime']]+=1
    for k in ('assoc','birth','match'):
     if abs(c[k]-m.HOSTS[host][k])>1e-9:changes[k]+=1
    if c.get('n_rescued',0)>0:changes['frames_with_rescue']+=1
    changes['rescued_boxes']+=c.get('n_rescued',0)
    if y is None:cold_frames+=1
    else:
     n+=np.bincount(y,minlength=3);tp+=np.bincount(y[hits[im['id']]],minlength=3)
    if x is not None and y is not None:
     np.add.at(cm,(x,y),1);seqs[seq]['same']+=int((x==y).sum());seqs[seq]['n']+=len(x)
     mode_same+=int(b['regime']==c['regime']);mode_n+=1;seqs[seq]['mode_same']+=int(b['regime']==c['regime']);seqs[seq]['frames']+=1
   prec.append({'host':host,'stream':stream,'transform':tf or 'original','groups':{g:{'candidates':int(n[i]),'matched':int(tp[i]),'precision':float(tp[i]/n[i]) if n[i] else None} for i,g in enumerate(['background','uncertain','confident'])},'mode_frames':dict(modes),'host_changes':dict(changes),'cold_frames_excluded_from_precision':cold_frames})
   if tf:out.append({'host':host,'stream':stream,'transform':tf,'same_group':int(np.trace(cm)),'total_candidates':int(cm.sum()),'agreement':float(np.trace(cm)/cm.sum()),'mode_same':mode_same,'mode_frames':mode_n,'mode_agreement':mode_same/mode_n,'confusion_original_rows_transformed_columns':cm.tolist(),'per_sequence':dict(seqs)})
   print('audit',name,flush=True)
save('B5_group_agreement.json',{'method':'same candidate row in original/transformed st stream, causal logged logit thresholds before current-frame duplicate filtering; exclude frames where either band unavailable; mode agreement same eligible frames; groups are numeric Otsu bands even when background check forces clean. No GT used.','conditions':out,'wall_seconds':time.monotonic()-start})
save('B4_group_precision.json',{'method':'all raw candidates jointly assigned one-to-one to val_half pedestrian annotations using Hungarian with IoU>=0.5 eligible (maximize count then IoU); group precision matched/candidates; ignores not separately removed, diagnostic not TrackEval precision; cold excluded; group labels remain numeric bands when no-background override active. Counts pooled across 7 sequences.','conditions':prec,'wall_seconds':time.monotonic()-start})
print('B4 B5 complete',time.monotonic()-start,flush=True)
