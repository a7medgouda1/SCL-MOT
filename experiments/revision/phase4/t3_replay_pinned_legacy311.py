"""Historical val-half replay only, original runner and pinned upstream tracker files."""
import pathlib,sys,os,json,hashlib,importlib.util,ast,numpy as np
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase4';ext=pathlib.Path(os.environ['ACMOT_EXT'])
label,arm=sys.argv[1:];assert label in ('PD-SORT','Hybrid-SORT') and arm in ('BASELINE','V7f')
root=p/'T3_pinned_inputs';pd=root/'PD-SORT';hs=root/'Hybrid-SORT';dets=pd/'res_mot/MOT17-val/yolox_x_ablation_results/oc-pd-cmc-pdlev5'
seqs=['02','04','05','09','10','11','13'];assert sorted(x.name for x in dets.glob('*.txt'))==[f'MOT17-{s}-FRCNN_detections.txt' for s in seqs]
ann=json.loads((ext/'data_mirror/MOT17/annotations/val_half.json').read_text());assert sorted({x['file_name'].split('/')[0] for x in ann['images']})==[f'MOT17-{s}-FRCNN' for s in seqs]
l=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==v for n,v in l.items())
# Reproduce removed scalar aliases in memory only, as documented compatibility adaptation.
if 'float' not in np.__dict__:np.float=float
if 'int' not in np.__dict__:np.int=int
path=r/'tools/v7/external'/('pdsort_v7.py' if label=='PD-SORT' else 'hybridsort_v7.py')
spec=importlib.util.spec_from_file_location('historical_runner',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
if label=='PD-SORT':m.PD=pd;m.RES=dets.parent
else:m.HS=hs;m.DETS=dets
out=p/'T3_replay_runs';name=('PD' if label=='PD-SORT' else 'HS311')+'_'+arm
assert not (out/'MOT17-val'/name).exists(),'Preserve prior attempt; do not overwrite'
sys.argv=[str(path),'--system',arm,'--name',name,'--root',str(out)]
m.main()
assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==v for n,v in l.items())
print('T3 ARM COMPLETE',label,arm,'LOCK',len(l),flush=True)
