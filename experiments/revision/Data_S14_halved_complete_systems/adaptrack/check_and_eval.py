"""AdapTrack halved-score arm: code-path check + evaluation of the determined output (see DECISION.md)."""
import os, sys, json, hashlib, pickle, pathlib
import numpy as np
D = pathlib.Path(__file__).resolve().parent; H = D.parent; P = H.parent
E = pathlib.Path(os.environ['ACMOT_EXT'])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
plan = json.loads((H / 'PLAN.json').read_text())
V = P / 'extra_adaptrack_full_match_20261202_v1'
rel = json.loads((V / 'VERIFIED_RELEASE.json').read_text())
bad = [k for k, v in rel['verified_files'].items() if sha(V / 'vendor' / k) != v]
assert not bad, bad
opts = (V / 'vendor/3. AdapTrack/opts.py').read_text(); track = (V / 'vendor/3. AdapTrack/track.py').read_text()
assert "opt.conf_thresh = 0.6 if opt.dataset == 'MOT17' else 0.4" in opts
assert "if confidence < opt.conf_thresh:" in track
datafile = E / 'runs/sparsetrack_A_official/published_detections.pkl'
assert sha(datafile) == plan['det_sha']
data = pickle.loads(datafile.read_bytes())
ann = json.loads((E / 'data_mirror/MOT17/annotations/val_half.json').read_text())
counts = {}
for seq, N in plan['sequences'].items():
    ims = [x for x in ann['images'] if x['file_name'].startswith(seq + '/')]
    assert [i['frame_id'] for i in ims] == list(range(1, N + 1))
    n_all = n_keep = 0; mx = 0.0
    for im in ims:
        d = np.asarray(data[im['file_name']], np.float64).reshape(-1, 5).copy()
        s = 0.5 * np.clip(d[:, 4], 1e-6, 1 - 1e-6)
        n_all += len(s); n_keep += int((s >= 0.6).sum()); mx = max(mx, float(s.max()) if len(s) else 0.0)
    counts[seq] = {'candidates': n_all, 'at_or_above_0.6_after_halving': n_keep, 'max_halved_score': mx}
    assert n_keep == 0
out = D / 'runs/MOT17-val/AdapTrackHalved/data'; out.mkdir(parents=True, exist_ok=True)
from tools.v7.mot17_eval_v7 import load_mot17_eval
import trackeval
me = load_mot17_eval()
res = {}
for seq, N in plan['sequences'].items():
    (out / (seq + '.txt')).open('x').write('')
    ec = trackeval.Evaluator.get_default_eval_config()
    ec.update(dict(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False, TIME_PROGRESS=False, DISPLAY_LESS_PROGRESS=True))
    dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dc.update(dict(GT_FOLDER=str(me.GT), TRACKERS_FOLDER=str(D / 'runs'), BENCHMARK='MOT17', SPLIT_TO_EVAL='val', TRACKERS_TO_EVAL=['AdapTrackHalved'], TRACKER_SUB_FOLDER='data', PRINT_CONFIG=False, SEQ_INFO={seq: N}))
    rr, err = trackeval.Evaluator(ec).evaluate([trackeval.datasets.MotChallenge2DBox(dc)], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()])
    res[seq] = me.combine([rr['MotChallenge2DBox']['AdapTrackHalved'][seq]['pedestrian']])
u = {'status': 'COMPLETE_HALVED_CODEPATH', 'plan_sha256': sha(H / 'PLAN.json'), 'detections_sha256': sha(datafile),
     'release_files_verified': len(rel['verified_files']), 'counts': counts, 'AdapTrackHalved': res}
(D / 'RESULT.json').open('x').write(json.dumps(u, indent=2) + '\n')
print(json.dumps({k: {m: v.get(m) for m in ('HOTA', 'MOTA', 'IDF1', 'FN')} for k, v in res.items()}, indent=1))
print(json.dumps(counts, indent=1))
