"""DanceTrack val detector-swap run (PLAN.json). Copy of Data S16 run_dance.py; only the detection source and arm list differ.
Per-frame loop copied from
tools/v7/external/mot17_bytetrack_v7.py main(); only the detection/sequence
source differs (DanceTrack pickle + seqinfo.ini). No images, motion=None."""
import os,json,hashlib,pathlib,pickle,time,collections,importlib.util,configparser
import numpy as np
X=pathlib.Path(__file__).resolve().parent; D=X.parent; R=pathlib.Path(os.environ['ACMOT_ROOT'])
W=pathlib.Path.home()/'acmot_work/dancetrack'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def lockcheck():
 L=json.loads((D/'LOCK_BEFORE.json').read_text())['actual'];assert len(L)==12 and all(sha(R/k)==v for k,v in L.items()),'LOCK'
lockcheck()
assert sha(X/'PLAN.json')==(X/'PLAN_SHA256.txt').read_text().split()[0],'PLAN'
import sys
DETN=sys.argv[1]; DET=X/'colab/result'/f'det_{DETN}_736.pickle'; DMETA=json.loads((X/'colab/result'/f'det_{DETN}_736.json').read_text())
assert DMETA['detector']==DETN and sha(DET)==DMETA['pickle_sha256'],'DET'
LAB=W/'labels/val'
sp=importlib.util.spec_from_file_location('mr',R/'tools/v7/external/mot17_bytetrack_v7.py');mr=importlib.util.module_from_spec(sp);sp.loader.exec_module(mr)
from acmot_v7 import HostContract,V7Layer,spec_from_dict
from adapters.trackers.bytetrack import ByteTrackAdapter
from adapters.types import Detection
from tools.v7.systems import parse
from ultralytics.trackers.basetrack import BaseTrack
dets=pickle.load(open(DET,'rb')); seqs=sorted(dets); assert len(seqs)==25 and sorted(p.name for p in LAB.iterdir())==seqs,'SEQS'
info={}
for s in seqs:
 c=configparser.ConfigParser();c.read(LAB/s/'seqinfo.ini');q=c['Sequence'];info[s]=(int(q['seqLength']),int(q['imHeight']),int(q['imWidth']))
RUNS=X/'runs'
def run(host_name,system,name):
 hc=mr.HOSTS[host_name];host=HostContract(assoc=hc['assoc'],birth=hc['birth'],low=hc['low'],match=hc['match'])
 base,ov,tf,floor,_=parse(system);assert floor is None;spec=spec_from_dict(dict(ov,name=base))
 out=RUNS/name/'data';out.mkdir(parents=True,exist_ok=True);modes=collections.Counter();ndet=0
 for s in seqs:
  n,H,Wd=info[s];BaseTrack.reset_id()
  tr=mr.OCSortHost(hc) if host_name=='ocsort' else ByteTrackAdapter(high=hc['assoc'],low=hc['low'],new=hc['birth'],buffer=30,match=hc['match'],fuse=True)
  layer=V7Layer(spec,host);rows=[]
  for fid in range(1,n+1):
   d=np.asarray(dets[s].get(fid,np.zeros((0,6))),np.float64).reshape(-1,6)[:,:5].copy();ndet+=len(d)
   if tf is not None: d[:,4]=mr.TRANSFORMS[tf](np.clip(d[:,4],1e-6,1-1e-6))
   dec=layer.step(d[:,:4],d[:,4],None,classes=np.zeros(len(d),int))
   keep,sc,assoc,birth,match,log=dec.keep,dec.scores,dec.assoc,dec.birth,dec.match,dec.log
   dl=[Detection(x1=float(d[k,0]),y1=float(d[k,1]),x2=float(d[k,2]),y2=float(d[k,3]),confidence=float(v),class_id=0) for k,v in zip(keep,sc)]
   tr.set_association_tolerance(match)
   if host_name=='ocsort':
    tracks=tr.update([[x.x1,x.y1,x.x2,x.y2,x.confidence] for x in dl],(H,Wd),min(assoc,birth))
   else:
    tracks=tr.update(dl,(H,Wd),association_threshold=assoc,birth_threshold=birth)
   layer.observe([[t.x1,t.y1,t.x2,t.y2] for t in tracks],[t.track_id for t in tracks])
   for t in tracks:
    w,hh=t.x2-t.x1,t.y2-t.y1
    if hc['filt'] and (w/max(hh,1e-9)>1.6 or w*hh<=hc.get('min_area',100)):continue
    rows.append(f"{fid},{t.track_id},{t.x1:.2f},{t.y1:.2f},{w:.2f},{hh:.2f},{t.confidence:.2f},-1,-1,-1\n")
   modes[str(log.get('regime','none'))]+=1
  open(out/f'{s}.txt','w').writelines(rows)
 json.dump(dict(host=host_name,system=system,motion_cue=None,modes=dict(modes),n_det=ndet,acmot_v7_sha256=sha(R/'acmot_v7.py'),det_sha256=sha(DET)),open(RUNS/name/'meta.json','w'),indent=1)
THR='V7f@scores=raw@rescue=none@motion=False@dup=none@dup_clean=none'
if __name__=='__main__':
 t0=time.monotonic()
 for host_name in ('official','ultra','ocsort'):
  for arm,system in (('NATIVE','NATIVE'),('V7f','V7f'),('THR',THR)):
   name=f"DS_{DETN}_{host_name}_{arm}"
   if (RUNS/name/'meta.json').exists():continue
   s=time.monotonic();run(host_name,system,name);print(name,'done',round(time.monotonic()-s,1),'s',json.load(open(RUNS/name/'meta.json'))['modes'],flush=True)
 lockcheck();print('TRACKING DONE',DETN,round(time.monotonic()-t0),'s',flush=True)
