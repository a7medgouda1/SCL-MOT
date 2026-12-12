import pathlib,os,sys,json,time,hashlib,collections,importlib.util,numpy as np
from acmot_v7 import V7Layer,HostContract,spec_from_dict
from tools.v7.systems import parse
from adapters.trackers.bytetrack import ByteTrackAdapter
from adapters.types import Detection
from ultralytics.trackers.basetrack import BaseTrack
sys.path.insert(0,os.environ["ACMOT_TRACKEVAL"])
from tools.run_policy_validation import CachedDetector
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase1';e=pathlib.Path(os.environ['ACMOT_EXT']);t=time.monotonic()
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items())
sp=importlib.util.spec_from_file_location('motrunner',r/'tools/v7/external/mot17_bytetrack_v7.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
# Only image metadata/file identifiers used; no GT, no evaluation, no detector inference.
ann=json.loads((e/'data_mirror/MOT17/annotations/val_half.json').read_text());ann={'images':ann['images']};raw=m.load_stream('st',ann)
ms=sorted({im['file_name'].split('/')[0] for im in ann['images']})[0]
mi=[im for im in ann['images'] if im['file_name'].split('/')[0]==ms];mi=mi[:len(mi)//2]
mot=[(raw[im['file_name']],np.zeros(len(raw[im['file_name']]),int),(im['height'],im['width']),None) for im in mi]
vp=r/'outputs/det_cache_val_native/yolov8';vf=sorted(vp.glob('*.npz'))
assert len(vf)==7
# Deterministic predeclared first lexicographic sequence, no selection on modes.
v=vf[0];cd=CachedDetector(str(v));vis=[]
for i in range(1,cd.frames+1):
 cd.frame=i;det=cd.detect(None,0,None,736)
 a=np.array([[x.x1,x.y1,x.x2,x.y2,x.confidence] for x in det]).reshape(-1,5)
 vis.append((a,np.array([x.class_id for x in det]),cd.shape,cd.visual_dict(i).get('motion')))
h=m.HOSTS['ultra'];contract=HostContract(**{k:h[k] for k in ('assoc','birth','low','match')});base,ov,_,_,_=parse('V7f');spec=spec_from_dict(dict(ov,name=base))
reference=json.loads((p/'mode_splice.json').read_text());rows=[]
def save():
 (d/'phase4/splice_rho_check.json').write_text(json.dumps({'protocol':'Label-free; first lexicographic MOT17 ST sequence first half, first lexicographic VisDrone val-7 YOLOv8n entire cached sequence, both orders. Single continuous frozen V7f state and original ultra tracker contract; no reset at splice; MOT17 motion=None, VisDrone cached motion; per-frame modes and rho evidence; no GT/metrics. Lag = first opposite clean/noisy mode frame minus splice frame, null if never switches.','MOT17':ms,'MOT17_frames':len(mot),'VisDrone':v.stem,'VisDrone_frames':len(vis),'conditions':rows,'wall_seconds':time.monotonic()-t},indent=2)+'\n')
for label,a,b in [('mot_to_vis',mot,vis),('vis_to_mot',vis,mot)]:
 BaseTrack.reset_id();tr=ByteTrackAdapter(high=h['assoc'],low=h['low'],new=h['birth'],buffer=30,match=h['match'],fuse=True);layer=V7Layer(spec,contract);modes=[];rho_rows=[]
 for i,(x,cls,shape,motion) in enumerate(a+b,1):
  dec=layer.step(x[:,:4],x[:,4],motion,classes=cls)
  dets=[Detection(x1=float(x[k,0]),y1=float(x[k,1]),x2=float(x[k,2]),y2=float(x[k,3]),confidence=float(s),class_id=int(cls[k])) for k,s in zip(dec.keep,dec.scores)]
  tr.set_association_tolerance(dec.match);tracks=tr.update(dets,shape,association_threshold=dec.assoc,birth_threshold=dec.birth)
  layer.observe([[q.x1,q.y1,q.x2,q.y2] for q in tracks],[q.track_id for q in tracks]);modes.append(dec.log['regime']);rho_rows.append({'frame':i,'rho':dec.log.get('rho'),'rho_bar':dec.log.get('rho_bar'),'background_override':bool(getattr(layer,'_no_bg',False)) if 'rho' in dec.log else None,'mode':dec.log['regime']})
 splice=len(a)+1;before=modes[splice-2];switch=next((i+1 for i in range(splice-1,len(modes)) if modes[i] in ('clean','noisy') and modes[i]!=before),None)
 assert modes==next(q['per_frame_mode'] for q in reference['conditions'] if q['order']==label)
 segments=[]
 for source,start,end in [('first',1,splice-1),('second',splice,len(modes))]:
  z=rho_rows[start-1:end];valid=[x for x in z if x['rho'] is not None];n=sum(x['rho']>=.5 for x in valid);segments.append(dict(segment=source,start=start,end=end,frames=len(z),mode_start=z[0]['mode'],mode_end=z[-1]['mode'],modes=dict(collections.Counter(x['mode'] for x in z)),valid_rho=len(valid),clean_evidence=n,share_valid=n/len(valid) if valid else None,share_all=n/len(z),background_overrides=sum(x['background_override'] is True for x in z)))
 rows.append({'segments':segments,'rho_per_frame':rho_rows,'exact_original_modes':True,'order':label,'splice_frame':splice,'mode_before':before,'first_mode_change_frame':switch,'lag_frames':None if switch is None else switch-splice,'per_frame_mode':modes});save();print(label,'splice',splice,'before',before,'first switch',switch,'lag',rows[-1]['lag_frames'],flush=True)
assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());print('MODE SPLICE COMPLETE',time.monotonic()-t,'LOCK',len(lock),flush=True)
