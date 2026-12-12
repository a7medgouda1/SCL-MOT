"""Use the original cache CLI on complete, CRC-verified KITTI training sequences during C1."""
import os,sys,pathlib,json,hashlib,zlib,time,fcntl,datetime,numpy as np
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase6';w=pathlib.Path.home()/'acmot_work/kitti'
cache=w/'det_cache_kitti_native_revision';staging=w/'prebuild_cache_staging';start=time.monotonic()
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual']
def check():
 assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());return len(lock)
check()
claim=(p/'C2_shared_cache.lock').open('a');fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
rows=json.loads((d/'phase2/training_members.json').read_text());assert len(rows)==8008
seqs={f'{i:04d}':[] for i in range(21)}
for q in rows:
 s,n=q['name'].split('/')[-2:];seqs[s].append(q)
weights={'yolov8':(r.parent/'CUE_SELECTION/yolov8n.pt','f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'),'rtdetr':(r/'rtdetr-l.pt','6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f')}
for f,h in weights.values():assert hashlib.sha256(f.read_bytes()).hexdigest()==h
import torch
import ultralytics.utils as uu
import ultralytics.utils.torch_utils as ut
import adapters.detectors.yolov8 as y8
import adapters.detectors.rtdetr as rt
uu.NUM_THREADS=4;ut.NUM_THREADS=4;torch.set_num_threads(4);uu.ONLINE=False
if hasattr(uu,'AUTOINSTALL'):uu.AUTOINSTALL=False
y8.auto_device=lambda:'cpu';rt.auto_device=lambda:'cpu'
from tools import cache_detections
from tools.visual_cues import one
out=p/'C2_prebuild_progress.json'
verified=set();completed=[];status='RUNNING';current=None
if out.exists():raise RuntimeError('Existing prebuild progress; inspect before relaunch')
def save():
 q={'status':status,'verified_complete_sequences':sorted(verified),'completed':completed,'current':current,'device':'cpu','threads':torch.get_num_threads(),'torch':torch.__version__,'cache':str(cache),'seconds':time.monotonic()-start,'checked_at':datetime.datetime.now().astimezone().isoformat(),'lock_count':check()}
 out.write_text(json.dumps(q,indent=2)+'\n')
def verify_ready(s):
 if s in verified:return True
 files=[]
 for x in seqs[s]:
  n=x['name'].split('/')[-1];f=w/'png'/s/n
  if not f.is_file() or f.stat().st_size!=x['size']:return False
  files.append((x,f))
 for x,f in files:
  if zlib.crc32(f.read_bytes())!=x['crc']:return False
 view=w/'view/sequences'/s;view.mkdir(parents=True,exist_ok=True)
 for x,f in files:
  q=view/(f.stem+'.jpg')
  if q.exists() or q.is_symlink():assert q.is_symlink() and q.resolve()==f.resolve()
  else:
   try:q.symlink_to(f.resolve())
   except FileExistsError:assert q.is_symlink() and q.resolve()==f.resolve()
 assert len(list(view.glob('*.jpg')))==len(files)
 verified.add(s);save();print('COMPLETE CRC VERIFIED',s,len(files),flush=True)
 return True
def verify(det,s,f):
 n=len(seqs[s])
 with np.load(f,allow_pickle=False) as z:
  if det=='visual_cues':assert z['cues'].shape==(n,5) and np.isfinite(z['cues']).all()
  else:
   a=z['det_736'];assert int(z['frames'])==n and z['visual'].shape==(n,3) and a.ndim==2 and a.shape[1]==7 and np.isfinite(a).all()
   assert np.all((a[:,0]>=1)&(a[:,0]<=n)) and np.all((a[:,5]>=.01)&(a[:,5]<=1)) and np.isin(a[:,6],[0,2,5,7]).all()
 return {'detector':det,'sequence':s,'frames':n,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size}
def build(det,s):
 global current
 dst=cache/det;dst.mkdir(parents=True,exist_ok=True);target=dst/(s+'.npz')
 current={'detector':det,'sequence':s,'frames':len(seqs[s]),'started':datetime.datetime.now().astimezone().isoformat()};save()
 if target.exists():q=verify(det,s,target);q['reused']=True
 else:
  stage=staging/det/s;stage.mkdir(parents=True,exist_ok=True);f=stage/(s+'.npz')
  assert not f.exists(),'Unvalidated previous staging output'
  if det=='visual_cues':one((w/'view/sequences'/s,f))
  else:
   task=dst/'task.json'
   if not task.exists():
    with task.open('x') as x:json.dump({'classes':[0,2]},x)
   assert json.loads(task.read_text())['classes']==[0,2]
   sys.argv=['cache_detections','--weights',str(weights[det][0]),'--dataset',str(w/'view'),'--output-dir',str(stage),'--sequences',s,'--resolutions','736','--floor','0.01']+(['--nms','0.7'] if det=='yolov8' else [])
   cache_detections.main()
  q=verify(det,s,f)
  assert not target.exists();os.link(f,target);assert verify(det,s,target)['sha256']==q['sha256']
  q['reused']=False
 assert torch.get_num_threads()==4
 completed.append(q);current=None;save();print('PREBUILD VERIFIED',det,s,q['frames'],flush=True)
try:
 save()
 while True:
  if (p/'C1_gate.json').exists():
   assert json.loads((p/'C1_gate.json').read_text())['status']=='PASS';status='READY_FOR_C2';save();break
  for s in sorted(seqs):verify_ready(s)
  jobs=[(det,s) for det in ('yolov8','visual_cues','rtdetr') for s in sorted(verified) if not any(q['detector']==det and q['sequence']==s for q in completed)]
  if jobs:build(*jobs[0])
  else:
   status='WAITING_FOR_COMPLETE_SEQUENCE';save();time.sleep(30);status='RUNNING'
except BaseException as exc:
 status='BLOCKED';save();print('PREBUILD ERROR',repr(exc),flush=True);raise
finally:
 print('PREBUILD LOCK',check(),flush=True)
