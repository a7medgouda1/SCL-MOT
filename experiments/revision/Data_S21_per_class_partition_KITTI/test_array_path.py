"""Check the per-candidate gate path of the host: V7f decisions forced through the array path
(all candidates with the same gate) must give the standard runner's tracks. No metric is computed."""
import json, pathlib, sys
import numpy as np

X = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(X))
import run_partition as rp   # noqa: E402

orig = rp._gates


def forced(dec, n, h):
    ga, gb, garr = orig(dec, n, h)
    if garr is None and n:
        return None, None, np.full(n, ga, float)
    return ga, gb, garr


rp._gates = forced
rows = []
for det in ('yolov8', 'rtdetr'):
    for system in ('V7f', 'V7f@t:scale05', 'V7f@trk:ocsort', 'V7f@t:scale05@trk:ocsort', 'V7f@trk:botsort'):
        for seq in ('0001', '0011', '0019'):
            l1, _, _ = rp.dev.track_sequence('kitti', system, det, seq)
            l2, _, n_arr = rp.track_sequence('kitti', system, det, seq, rp.acmot_v7.V7Layer)
            rows.append(dict(det=det, system=system, seq=seq, identical=l1 == l2, array_frames=n_arr,
                             lines=(len(l1), len(l2))))
            print(rows[-1], flush=True)
res = dict(passed=all(r['identical'] for r in rows), rows=rows)
(X / 'TESTS_ARRAY_PATH.json').write_text(json.dumps(res, indent=1) + '\n')
print('ARRAY PATH', 'PASS' if res['passed'] else 'FAIL', flush=True)
