
import os,sys,hashlib,pathlib,time,json,pickle,contextlib,io
import numpy as np,torch,cv2
D=pathlib.Path(__file__).parent;O=D.parent.parent/'extra_conftrack_full_match_20261202_v1';R=pathlib.Path(os.environ['ACMOT_ROOT']);E=pathlib.Path(os.environ['ACMOT_EXT']);P=D.parent.parent
V=P/'extra_conftrack_pilot_20261202_v1'; sys.path.insert(0,str(V/'vendor_release'))
if not hasattr(np,'float_'):np.float_=np.float64
if 'float' not in vars(np):np.float=float
if 'int' not in vars(np):np.int=int
from cfgs.conftrack import TrackerCFG
from lib.tracker.base_tracker import BaseTracker
from lib.tracker.detection.config_detection import get_detections
from lib.datasets.dataset_utils import InferenceTransform
from tools.v7.mot17_eval_v7 import load_mot17_eval
import trackeval
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=json.loads((P/'LOCK_BEFORE.json').read_text())['actual']
def integrity():assert len(lock)==12 and all(sha(R/k)==v for k,v in lock.items())
integrity()
manifest=json.loads((V/'VERIFIED_RELEASE_MANIFEST.json').read_text())
assert manifest['commit']=='57552426127773bbdf913990c625efc6cd80abfe'
assert all(sha(V/'vendor_release'/k)==v for k,v in manifest['verified_files'].items())
plan=json.loads((D.parent/'PLAN.json').read_text());seq=sys.argv[3]; N=plan['sequences'][seq]
meta=E/'data_mirror/MOT17/annotations/val_half.json'
datafile=E/'runs/sparsetrack_A_official/published_detections.pkl'
ims=[x for x in json.loads(meta.read_text())['images'] if x['file_name'].startswith(seq+'/')]
assert [i['frame_id'] for i in ims]==list(range(1,N+1))
assert sha(datafile)==plan['det_sha'];data=pickle.loads(datafile.read_bytes())
w=E/'TOPICTrack/external/weights/mot17_sbs_S50.pth'
assert sha(w)=='eb2e83afe774c85f20b735a7fabc423659c022387187eba449419c18dd6b4fa9'
expected=V/'vendor_release/pretrained/feature_extractor/fast_reid/mot17_sbs_S50.pth'
expected.parent.mkdir(parents=True,exist_ok=True)
assert expected.exists()
assert expected.resolve()==w.resolve()
cmc=O/'cmc_files/MOT17_ablation'/('GMC-'+seq.rsplit('-',1)[0]+'.txt');assert sha(cmc)==json.loads((O/'CMC_SHA256.json').read_text())[seq]
assert len(cmc.read_text().splitlines())==N
smoke=sys.argv[1]=='--smoke'
dev=torch.device(sys.argv[2]);assert dev.type in ('mps','cpu')
from lib.tracker.feature_extractor.fast_reid import fast_reid_wrapper as fw
original_setup=fw.setup_cfg
def portable_setup(path, opts):
 return original_setup(path,[*opts,'MODEL.DEVICE','cpu'])
fw.setup_cfg=portable_setup
cfg=TrackerCFG();cfg.half=False;cfg.cmc_result_dir=str(O/'cmc_files')
assert (cfg.detection_low_thr,cfg.detection_high_thr,cfg.track_new_thr,cfg.track_confirm_thr)==(0.1,0.6,0.1,0.7) and not hasattr(cfg,'cw_threshold')
cfg.detection_low_thr=0.05;cfg.detection_high_thr=0.3;cfg.track_new_thr=0.05;cfg.track_confirm_thr=0.35  # oracle retune x0.5 (PLAN.json)
assert cfg.use_extractor and cfg.use_cmc and cfg.type_cmc=='file'
torch.set_num_threads(4)
t=BaseTracker(cfg,dev)
t.extractor.model.to(dev).eval()
t.initialize(seq,'val')
assert t.extractor is not None and t.cmc is not None
p=InferenceTransform(); tall=time.monotonic()
lines=[];frames=[];calls=[]
hook=t.extractor.register_forward_hook(lambda m,ins,out:calls.append(len(out)))
with torch.inference_mode():
 for n,im in enumerate(ims[:6] if smoke else ims,1):
  frame=cv2.imread(str(E/'data_mirror/MOT17/train'/im['file_name']))
  assert frame is not None
  d=np.asarray(data[im['file_name']],np.float64).reshape(-1,5).copy()
  d[:,4]=0.5*np.clip(d[:,4],1e-6,1-1e-6)
  x=np.column_stack((d,np.zeros(len(d))))
  det=get_detections(cfg,x)
  imx=torch.from_numpy(p(frame,origin_size=True)).unsqueeze(0)
  t.predict(frame,det,img_idx=n-1)
  t.update(det,img_for_extractor=imx)
  frames.append({'frame':n,'raw_candidates':len(x),'retained_candidates':len(det)})
  if smoke:continue
  for tr in t.tracks:
   if n==1:
    if tr.conf<cfg.detection_high_thr:continue
   elif (cfg.save_only_matched and not tr.is_matched) or (cfg.save_only_confirmed and not tr.is_confirmed()):continue
   a,b,c,d=tr.get_xyxy()
   lines.append(f'{n},{tr.track_id},{a},{b},{c-a},{d-b},1,-1,-1,-1\n')
  if n%30==0: print('tracked',n,f'/{N}','ReID calls',len(calls),'sec',round(time.monotonic()-tall,1),flush=True)
hook.remove()
assert t.cmc.current_cmc_file and len(t.cmc.current_cmc_file)==N  # ReID-call count is recorded, not asserted (halved scores may never reach the ReID gate)
integrity()
print('TRACKER_OK',len(frames),'reid calls',len(calls),'embeddings',sum(calls),'sec',time.monotonic()-tall,flush=True)
if smoke:sys.exit(0)
out=D/'runs/MOT17-val/ConfTrackHalvedRetuned/data';out.mkdir(parents=True,exist_ok=True)
tr=out/(seq+'.txt');tr.open('x').write(''.join(lines))
me=load_mot17_eval()
ec=trackeval.Evaluator.get_default_eval_config()
ec.update(dict(USE_PARALLEL=False,PRINT_RESULTS=False,PRINT_CONFIG=False,OUTPUT_SUMMARY=False,OUTPUT_DETAILED=False,PLOT_CURVES=False,TIME_PROGRESS=False,DISPLAY_LESS_PROGRESS=True))
dc=trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
dc.update(dict(GT_FOLDER=str(me.GT),TRACKERS_FOLDER=str(D/'runs'),BENCHMARK='MOT17',SPLIT_TO_EVAL='val',TRACKERS_TO_EVAL=['ConfTrackHalvedRetuned'],TRACKER_SUB_FOLDER='data',PRINT_CONFIG=False,SEQ_INFO={seq:N}))
rr,err=trackeval.Evaluator(ec).evaluate([trackeval.datasets.MotChallenge2DBox(dc)],[trackeval.metrics.HOTA(),trackeval.metrics.CLEAR(),trackeval.metrics.Identity()])
new=me.combine([rr['MotChallenge2DBox']['ConfTrackHalvedRetuned'][seq]['pedestrian']])
ref={}
for name in ('BY_official_st_NATIVE_t_scale05','BY_official_st_V7f_t_scale05'):
 f=P/'phase1/runs/MOT17-val'/name/'trackeval_per_seq.pkl'
 ref[name]={'cache_sha256':sha(f),'scores':me.combine([pickle.loads(f.read_bytes())[seq]])}
u={'status':'COMPLETE_HALVED_RETUNED','sequence':seq,'frames':N,'ConfTrackHalvedRetuned':new,'reference':ref,'pilot_device':str(dev),'reid_calls':len(calls),'embeddings':sum(calls),'plan_sha256':sha(D.parent/'PLAN.json'),'detections_sha256':sha(datafile),'prediction_sha256':sha(tr),'weights_sha256':sha(w),'cmc_sha256':sha(cmc),'frozen_files_match':12}
(D/(seq+'.result.json')).open('x').write(json.dumps(u,indent=2)+'\n')
print(json.dumps(u,indent=2),flush=True)

