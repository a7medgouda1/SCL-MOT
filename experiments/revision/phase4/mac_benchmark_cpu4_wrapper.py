"""Execute original benchmark.main/run/stats, instrument without editing source."""
import os,sys,pathlib,json,hashlib,threading,time,resource,subprocess,importlib.util,numpy as np,psutil
import torch,cv2
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase4';repeat=int(sys.argv[1]);gate=json.loads((p/'mac_benchmark_data_gate.json').read_text())
assert gate['status']=='PASS'
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items())
w=pathlib.Path(gate['weights']);assert hashlib.sha256(w.read_bytes()).hexdigest()==gate['weights_sha256']
torch.set_num_threads(4);torch.set_num_interop_threads(1)
import adapters.detectors.yolov8 as y8
import ultralytics.utils as uu
import ultralytics.utils.torch_utils as ut
# Runtime override only: select_device otherwise resets the thread count to 5.
uu.NUM_THREADS=4;ut.NUM_THREADS=4;torch.set_num_threads(4)
# Original auto device would select MPS on this Mac. Force CPU to match requested protocol.
y8.auto_device=lambda:'cpu'
spec=importlib.util.spec_from_file_location('original_benchmark',r/'tools/v7/benchmark.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
original_run=m.run;original_stats=m.stats
proc=psutil.Process();rss={};records={};details={}
view=p/'mac_benchmark_view'
for seq,v in gate['sequences'].items():
 dst=view/seq;dst.mkdir(parents=True,exist_ok=True)
 for f in sorted(pathlib.Path(v['path']).glob('*.png')):
  link=dst/(f.stem+'.jpg')
  if not link.exists():link.symlink_to(f.resolve())
  assert link.resolve()==f.resolve()
 assert len(list(dst.glob('*.jpg')))==v['frames']
def save():
 q={'repeat':repeat,'hardware':{'chip':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),'physical_cores':psutil.cpu_count(logical=False),'logical_cores':psutil.cpu_count(),'ram_bytes':psutil.virtual_memory().total,'macos':subprocess.check_output(['sw_vers','-productVersion'],text=True).strip(),'torch':torch.__version__,'threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),'opencv_threads':cv2.getNumThreads(),'OMP_NUM_THREADS':os.getenv('OMP_NUM_THREADS'),'device':'cpu'},'rss_sampling':'Per-arm maximum observed process RSS, sampled every 10ms during original run, including loaded detector; separate fresh process per repeat, original baseline then V7f; cumulative process high-water separately recorded, not an independent arm-specific high-water.','per_sequence':details,'arm_peak_rss_bytes':rss,'records':records}
 f=p/f'mac_benchmark_cpu4_repeat{repeat}_raw.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(q,indent=2)+'\n');os.replace(tmp,f)
def run(arm,frames,det,cfg,warmup):
 assert str(det.device)=='cpu' and torch.get_num_threads()==4
 stop=threading.Event();peak=[proc.memory_info().rss]
 def sample():
  while not stop.wait(.01):peak[0]=max(peak[0],proc.memory_info().rss)
 th=threading.Thread(target=sample,daemon=True);th.start();t=time.monotonic()
 try:rec=original_run(arm,frames,det,cfg,warmup)
 finally:stop.set();th.join();peak[0]=max(peak[0],proc.memory_info().rss)
 assert torch.get_num_threads()==4
 seq=pathlib.Path(frames[0]).parent.name;rss[arm]=max(rss.get(arm,0),peak[0]);records.setdefault(arm,[]).extend(rec)
 details.setdefault(arm,{})[seq]={'n':len(rec),'peak_rss_bytes':peak[0],'cumulative_process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'seconds':time.monotonic()-t}
 save();print('BENCH',repeat,arm,seq,len(rec),'peak RSS',peak[0],flush=True);return rec
def stats(rec):
 q=original_stats(rec)
 for k in ('read','det','ctrl','trk','pipe','e2e'):q[k]['sd_ms']=float(np.std([1000*x[k] for x in rec],ddof=1))
 return q
m.run=run;m.stats=stats
out=p/f'mac_benchmark_cpu4_repeat{repeat}.json';assert not out.exists()
sys.argv=['benchmark','--weights',str(w),'--view',str(view),'--seqs','0001','0009','0019','--warmup','10','--out',str(out)]
m.main();q=json.loads(out.read_text());assert all(x['frames']==2279 for x in q['arms'].values())
q['peak_rss_bytes']=rss;q['repeat']=repeat;q['measurement']='Second device, not reproduction of cloud timing. Original benchmark.main/run, CPU and 4 intra-op threads forced via runtime-only adapter/Ultralytics settings; SD added from raw stage timings; per-arm RSS sampled.'
out.write_text(json.dumps(q,indent=2)+'\n')
assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());print('BENCH REPEAT COMPLETE',repeat,'LOCK',len(lock),flush=True)
