import pathlib,json,hashlib,collections,pickle,sys,os
import numpy as np,cv2
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'phase6'))
from kitti_common import *
from acmot_v7 import V7Layer,HostContract,spec_from_dict,motion_cue,iou_matrix
from tools.v7 import systems
lockcheck();dev,ke=setup()
from tools.run_policy_validation import CachedDetector
out=pathlib.Path(__file__).parent
cache=pathlib.Path(dev.SPLITS['kitti']['native'])
rows={}; candidates={}; best={}
def save():
 (out/'R1_9_failure_results.json').write_text(json.dumps({'scope':'KITTI training 0000–0020 only; original-score cached detections and existing SCL outputs. Diagnostic case selection, no tuning. Synthetic perturbations do not rerun detector/tracker and cannot establish end-to-end accuracy.','results':rows,'lock':lockcheck()},indent=2,default=float)+'\n')
def put(k,v,score):
 if k not in best or score>best[k][0]:best[k]=(score,v)
def img(seq,frame):
 f=sorted((w/'view/sequences'/seq).glob('*.jpg'))[frame-1];a=cv2.imread(str(f));assert a is not None
 return a,f
def draw(k,v):
 a,f=img(v['seq'],v['frame'])
 for b in v.get('boxes',[]):
  x1,y1,x2,y2=map(int,b['box']);color=(35,180,35) if b.get('matched',False) else (40,70,235)
  cv2.rectangle(a,(x1,y1),(x2,y2),color,1)
 for g in v.get('gt',[]):
  x1,y1,x2,y2=map(int,g['box']);cv2.rectangle(a,(x1,y1),(x2,y2),(230,200,20),2)
 cv2.imwrite(str(out/(k+'.png')),a)
 v['figure']=k+'.png';v['source_frame']=str(f);v['frame_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
# Synthetic score-window tests: fixed non-overlapping geometry, no GT.
synthetic={}
for name,make in [('empty',lambda i:[]),('one_total',lambda i:[.8] if i==1 else []),('two_total',lambda i:[.2,.8] if i==1 else []),('constant',lambda i:[.4]*12),('unimodal',lambda i:np.clip(np.random.default_rng(42+i).normal(.65,.025,30),.001,.999)),('skewed',lambda i:[.02]*28+[.3,.85])]:
 layer=V7Layer(spec_from_dict(dict(systems.SYSTEMS['V7f'],name='V7f')),HostContract(**systems.HOST_BYTETRACK))
 trace=[]
 for i in range(1,13):
  scores=np.array(make(i) if i<12 else [.2,.8]);b=np.array([[j*20,0,j*20+10,10] for j in range(len(scores))],float).reshape(-1,4)
  dec=layer.step(b,scores,0.,classes=np.zeros(len(scores),int));layer.observe([],[])
  trace.append({'frame':i,'candidates':len(scores),'assoc':dec.assoc,'birth':dec.birth,'kept':len(dec.keep),'log':dec.log})
 synthetic[name]=trace
rows['synthetic_windows']=synthetic;save()
print('WINDOWS COMPLETE',[(k,v[-1]['log']['regime']) for k,v in synthetic.items()],flush=True)
# Deterministic case selection: strongest annotated occlusion count, max brightness change,
# minimum phase response, largest number of unmatched raw candidates, max per-frame
# class median-score gap (at least three matched candidates per class).
for seq in [f'{i:04d}' for i in range(21)]:
 gt=collections.defaultdict(list);allgt=collections.defaultdict(list)
 for line in (w/'gt/label_02'/f'{seq}.txt').read_text().splitlines():
  z=line.split()
  if len(z)<10 or int(z[1])<0 or z[2].lower() not in ('car','pedestrian'):continue
  item={'class':2 if z[2].lower()=='car' else 0,'box':list(map(float,z[6:10])),'occlusion':int(z[4]),'truncation':float(z[3])}
  allgt[int(z[0])+1].append(item)
  if item['occlusion']<=2 and item['truncation']<=0:gt[int(z[0])+1].append(item)
 with np.load(cache/'visual_cues'/f'{seq}.npz') as f:vis=f['cues']
 for i in range(1,len(vis)+1):
  g=allgt[i];occ=sum(x['occlusion']>=2 for x in g)
  put('dense_occlusion',{'seq':seq,'frame':i,'occluded_gt':occ,'gt_count':len(g),'gt':g},(occ,len(g)))
  if i>1 and np.all(np.isfinite(vis[i-2:i,1])):
   put('illumination_change',{'seq':seq,'frame':i,'brightness_previous':float(vis[i-2,1]),'brightness_current':float(vis[i-1,1]),'delta_brightness':float(vis[i-1,1]-vis[i-2,1])},abs(float(vis[i-1,1]-vis[i-2,1])))
  if i>1 and np.isfinite(vis[i-1,4]):
   put('low_phase_response',{'seq':seq,'frame':i,'motion':float(vis[i-1,3]),'response':float(vis[i-1,4])},-float(vis[i-1,4]))
 for det in ('yolov8','rtdetr'):
  cd=CachedDetector(str(cache/det/f'{seq}.npz'))
  with (p/'outputs/v7/kitti'/'V7f'/det/f'{seq}.trk.pkl').open('rb') as f:aud=pickle.load(f)['audit']
  for i in range(1,cd.frames+1):
   cd.frame=i;raw=cd.detect(None,0.,None,736)
   b=np.array([[x.x1,x.y1,x.x2,x.y2] for x in raw]).reshape(-1,4);cs=np.array([x.class_id for x in raw]);sc=np.array([x.confidence for x in raw])
   h=set()
   for c in (0,2):
    idx=np.flatnonzero(cs==c);g=np.array([x['box'] for x in gt[i] if x['class']==c]).reshape(-1,4)
    if len(idx) and len(g):
     M=iou_matrix(b[idx],g);m,n=linear_sum_assignment(-np.where(M>=.5,min(M.shape)+1+M,0));h.update(map(int,idx[m[M[m,n]>=.5]]))
   a=aud[i-1]
   unmatched=len(raw)-len(h)
   if len(raw) and unmatched>best.get('raw_unmatched_'+det,(-1,None))[0]:
    put('raw_unmatched_'+det,{'seq':seq,'frame':i,'detector':det,'raw_candidates':len(raw),'matched':len(h),'unmatched':unmatched,'unmatched_fraction':unmatched/len(raw),'mode':a['regime'],'kept':a.get('n_pass',0),'gt':gt[i],'boxes':[{'box':b[j].tolist(),'score':float(sc[j]),'matched':j in h} for j in np.argsort(sc)[-40:]]},unmatched)
   med=[np.median([sc[j] for j in h if cs[j]==c]) if sum(cs[j]==c for j in h)>=3 else None for c in (0,2)]
   if all(x is not None for x in med):
    gap=abs(float(med[0]-med[1]))
    if gap>best.get('class_gap_'+det,(-1,None))[0]:
     put('class_gap_'+det,{'seq':seq,'frame':i,'detector':det,'median_matched_pedestrian':float(med[0]),'median_matched_car':float(med[1]),'gap':gap,'matched_by_class':{str(c):sum(cs[j]==c for j in h) for c in (0,2)},'mode':a['regime'],'gt':gt[i],'boxes':[{'box':b[j].tolist(),'score':float(sc[j]),'matched':True} for j in sorted(h)]},gap)
 print('SCAN',seq,flush=True)
for k,(_,v) in best.items():
 draw(k,v)
 if k in ('illumination_change','low_phase_response'):
  prev,f=img(v['seq'],v['frame']-1);cv2.imwrite(str(out/(k+'_previous.png')),prev);v['previous_figure']=k+'_previous.png';v['previous_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
 rows[k]=v;save()
# Fixed same-frame synthetic image transforms, only test the frozen motion estimator.
a,f=img('0000',1);hh,ww=a.shape[:2];base,small=motion_cue(a)
trans={'identity':a,'translation_40px':cv2.warpAffine(a,np.float32([[1,0,40],[0,1,0]]),(ww,hh),borderMode=cv2.BORDER_REFLECT),'rotation_15deg':cv2.warpAffine(a,cv2.getRotationMatrix2D((ww/2,hh/2),15,1),(ww,hh),borderMode=cv2.BORDER_REFLECT),'zoom_1_2x':cv2.warpAffine(a,cv2.getRotationMatrix2D((ww/2,hh/2),0,1.2),(ww,hh),borderMode=cv2.BORDER_REFLECT),'darkening_0_2x':np.uint8(a.astype(float)*.2),'flat':np.zeros_like(a)}
tests={}
for k,b in trans.items():
 m,s=motion_cue(b,small);(dx,dy),resp=cv2.phaseCorrelate(np.float32(small),np.float32(s))
 cv2.imwrite(str(out/('synthetic_'+k+'.png')),b)
 tests[k]={'motion':m,'dx_quarter_px':dx,'dy_quarter_px':dy,'phase_response':resp,'figure':'synthetic_'+k+'.png'}
rows['synthetic_motion']={'source_frame':str(f),'source_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'transforms':tests,'note':'Synthetic diagnostic only; no detection/association/accuracy rerun. Phase response is not used by frozen motion_cue. Rotation and zoom not global translation.'}
save();print('R1.9 DIAGNOSTICS COMPLETE',list(rows),'LOCK',lockcheck()['count'],flush=True)
