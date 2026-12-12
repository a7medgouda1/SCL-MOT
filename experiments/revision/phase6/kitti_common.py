import os,sys,pathlib,json,hashlib,contextlib,io,numpy as np
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase6';w=pathlib.Path.home()/'acmot_work/kitti'
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual']
def lockcheck():
 a={n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in lock};assert a==lock
 return {'count':len(a),'all_match':True,'hashes':a}
def write(name,obj):
 (p/name).write_text(json.dumps(obj,indent=2,default=float)+'\n')
def setup():
 assert json.loads((p/'C1_gate.json').read_text())['status']=='PASS'
 g=json.loads((p/'C2_gate.json').read_text());assert g['status']=='PASS'
 sys.path.insert(0,os.environ['ACMOT_TRACKEVAL'])
 os.environ['ACMOT_KITTI_VIEW']=str(w/'view');os.environ['ACMOT_KITTI']=str(w);os.environ['V7_EXCLUDE']=''
 from tools.v7 import dev
 from tools.v7.kitti import kitti_eval as ke
 dev.SPLITS['kitti']['data']=str(w/'view');dev.SPLITS['kitti']['native']=g['cache'];dev.out_dir=lambda split:p/'outputs/v7'/split
 ke.ROOT=p
 assert dev.split_sequences('kitti')==[f'{n:04d}' for n in range(21)]
 return dev,ke
def subset(ke,host):
 # 0020 is excluded only from BoT-SORT, as predeclared in the historical table.
 if host!='botsort':ke.EXCLUDE=[];ke.GT=w/'gt';return
 gt=p/'gt_botsort20';gt.mkdir(exist_ok=True)
 link=gt/'label_02'
 if not link.exists():link.symlink_to(w/'gt/label_02')
 assert link.resolve()==(w/'gt/label_02').resolve()
 sm=gt/'evaluate_tracking.seqmap.training';s=''.join(x for x in (w/'gt/evaluate_tracking.seqmap.training').read_text().splitlines(True) if x.split()[0]!='0020')
 if not sm.exists():sm.write_text(s)
 assert sm.read_text()==s;ke.EXCLUDE=['0020'];ke.GT=gt
def combine(ke,arr):
 out=ke.combine(arr)
 H=ke.trackeval.metrics.HOTA()
 for c in ke.CLASSES:
  with contextlib.redirect_stdout(io.StringIO()):h=H.combine_sequences({str(i):x[c]['HOTA'] for i,x in enumerate(arr)})
  for k in ('DetA','AssA'):out[k+'_'+c[:3]]=100*float(np.mean(h[k]))
 for k in ('DetA','AssA'):out[k+'_avg']=(out[k+'_car']+out[k+'_ped'])/2
 for k in ('FP','FN'):out[k+'_sum']=out[k+'_car']+out[k+'_ped']
 return out
def track(dev,ke,det,system,host):
 subset(ke,host)
 for s in ke.seqs():dev.track_one(('kitti',system,det,s))
 return ke.evaluate(det,system)
def metrics(ke,arr):
 return {'pooled':combine(ke,arr),'per_sequence':{s:combine(ke,[a]) for s,a in zip(ke.seqs(),arr)}}
