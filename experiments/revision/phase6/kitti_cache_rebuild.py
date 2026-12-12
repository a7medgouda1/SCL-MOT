import os,sys,pathlib,json,hashlib,time,subprocess,importlib.util,numpy as np
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase6';w=pathlib.Path.home()/'acmot_work/kitti';cache=w/'det_cache_kitti_native_revision';start=time.monotonic()
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual']
def check():
 assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());return 12
import fcntl
cache_claim=(p/'C2_shared_cache.lock').open('a')
fcntl.flock(cache_claim,fcntl.LOCK_EX)
check();g=json.loads((p/'C1_gate.json').read_text());assert g['status']=='PASS' and g['verified_pngs']==8008 and len(g['sequences'])==21
seqs=sorted(g['sequences']);assert seqs==[f'{x:04d}' for x in range(21)]
weights={'yolov8':(r.parent/'CUE_SELECTION/yolov8n.pt','f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'),'rtdetr':(r/'rtdetr-l.pt','6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f')}
for f,h in weights.values():assert hashlib.sha256(f.read_bytes()).hexdigest()==h
import torch
import ultralytics.utils as uu
import ultralytics.utils.torch_utils as ut
import adapters.detectors.yolov8 as y8
import adapters.detectors.rtdetr as rt
# Historical cache recipe was CPU; do not change detector arguments or frozen files.
uu.NUM_THREADS=4;ut.NUM_THREADS=4;torch.set_num_threads(4)
uu.ONLINE=False
if hasattr(uu,'AUTOINSTALL'):uu.AUTOINSTALL=False
y8.auto_device=lambda:'cpu';rt.auto_device=lambda:'cpu'
sys.path.insert(0,str(r))
from tools import cache_detections
from tools.visual_cues import one
progress=[]
def verify(det,s):
 f=cache/det/(s+'.npz')
 with np.load(f,allow_pickle=False) as z:
  a=z['det_736'];n=int(z['frames']);assert n==g['sequences'][s] and z['visual'].shape==(n,3) and a.ndim==2 and a.shape[1]==7 and np.isfinite(a).all()
  assert np.all((a[:,0]>=1)&(a[:,0]<=n)) and np.all((a[:,5]>=.01)&(a[:,5]<=1)) and np.isin(a[:,6],[0,2,5,7]).all()
 return {'detector':det,'sequence':s,'frames':n,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size}
def save():
 (p/'C2_cache_progress.json').write_text(json.dumps({'device':'cpu','threads':torch.get_num_threads(),'torch':torch.__version__,'recipe':'736 px, FP32, floor .01; YOLO NMS .7; RT-DETR suppression argument ignored by unchanged adapter; classes inference [0,2,5,7], task [0,2]','cache':str(cache),'completed':progress,'seconds':time.monotonic()-start},indent=2)+'\n')
for det,(f,h) in weights.items():
 dst=cache/det;dst.mkdir(parents=True,exist_ok=True);task=dst/'task.json'
 if not task.exists():task.write_text(json.dumps({'classes':[0,2]},indent=2)+'\n')
 assert json.loads(task.read_text())['classes']==[0,2]
 # One sequence per invocation to checkpoint verified outputs, using the original cache CLI.
 for s in seqs:
  target=dst/(s+'.npz')
  if not target.exists():
   sys.argv=['cache_detections','--weights',str(f),'--dataset',str(w/'view'),'--output-dir',str(dst),'--sequences',s,'--resolutions','736','--floor','0.01']+(['--nms','0.7'] if det=='yolov8' else [])
   cache_detections.main()
  progress.append(verify(det,s));save();print('CACHE VERIFIED',det,s,flush=True)
vc=cache/'visual_cues';vc.mkdir(exist_ok=True)
for s in seqs:
 f=vc/(s+'.npz')
 # 2026-12-01 revision fix: reuse prebuild-verified cue files (deterministic); compute only missing ones.
 if not f.exists():one((w/'view/sequences'/s,f))
 with np.load(f,allow_pickle=False) as z:assert z['cues'].shape==(g['sequences'][s],5) and np.isfinite(z['cues']).all()
 progress.append({'detector':'visual_cues','sequence':s,'frames':g['sequences'][s],'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size});save()
 assert torch.get_num_threads()==4;print('CUES VERIFIED',s,flush=True)
(p/'C2_gate.json').write_text(json.dumps({'status':'PASS','completed':len(progress),'cache':str(cache),'seconds':time.monotonic()-start,'lock':check()},indent=2)+'\n')
