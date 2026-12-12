"""Colab: run YOLOv8n and RT-DETR-L on DanceTrack val through the repository detector adapters, with the KITTI
settings of PLAN.json, and store person detections as {seq: {frame: array(n,6) x1 y1 x2 y2 score class}}.
Usage: detect_dance.py <images_root containing <seq>/img1/*.jpg and seqinfo.ini> <yolov8n|rtdetr_l> <out_dir>"""
import sys, json, hashlib, pathlib, pickle, time, configparser
import numpy as np, cv2, torch
X = pathlib.Path(__file__).resolve().parent
plan = json.loads((X/'PLAN.json').read_text())
assert hashlib.sha256((X/'PLAN.json').read_bytes()).hexdigest() == (X/'PLAN_SHA256.txt').read_text().split()[0]
root, det, out = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
R = X.parents[3]
W = {'yolov8n': (R.parent/'CUE_SELECTION/yolov8n.pt', 'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36', 0.7),
     'rtdetr_l': (R/'rtdetr-l.pt', '6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f', 0.45)}[det]
assert hashlib.sha256(W[0].read_bytes()).hexdigest() == W[1], 'WEIGHTS'
from adapters.detectors.factory import create_detector
d = create_detector(str(W[0]), family='auto')
assert torch.cuda.is_available() and str(getattr(d, 'device', '')).startswith('cuda'), getattr(d, 'device', None)
seqs = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith('dancetrack'))
assert len(seqs) == 25, len(seqs)
res, stats, t0 = {}, {}, time.monotonic()
for s in seqs:
    c = configparser.ConfigParser(); c.read(root/s/'seqinfo.ini'); n = int(c['Sequence']['seqLength'])
    frames = sorted((root/s/'img1').glob('*.jpg')); assert len(frames) == n, (s, len(frames), n)
    res[s] = {}; cnt = 0
    for i, fp in enumerate(frames, 1):
        assert int(fp.stem) == i, (s, fp.name)
        im = cv2.imread(str(fp)); assert im is not None
        rows = [(x.x1, x.y1, x.x2, x.y2, x.confidence, x.class_id) for x in d.detect(im, confidence=0.01, suppression=W[2], resolution=736) if x.class_id == 0]
        res[s][i] = np.asarray(rows, np.float32).reshape(-1, 6); cnt += len(rows)
    stats[s] = dict(frames=n, detections=cnt)
    print(det, s, n, cnt, round(time.monotonic()-t0), 's', flush=True)
out.mkdir(parents=True, exist_ok=True)
f = out/f'det_{det}_736.pickle'
with open(f, 'xb') as h: pickle.dump(res, h, protocol=4)
allsc = np.concatenate([a[:, 4] for s in res for a in res[s].values() if len(a)])
meta = dict(detector=det, weights_sha256=W[1], suppression=W[2], resolution=736, floor=0.01, person_only=True,
            device=str(d.device), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
            ultralytics=__import__('ultralytics').__version__, seconds=time.monotonic()-t0, per_sequence=stats,
            n_detections=int(len(allsc)), score_quantiles={q: float(np.quantile(allsc, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            pickle_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
(out/f'det_{det}_736.json').write_text(json.dumps(meta, indent=1))
print('DETECT DONE', det, meta['n_detections'], meta['pickle_sha256'], flush=True)
