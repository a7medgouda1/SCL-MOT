"""Partition-only class-wise ablation on KITTI (plan: PLAN.json, hash in PLAN_SHA256.txt).

  python run_partition.py test     # equivalence checks, no metrics
  python run_partition.py run      # 12 cells, V7f reference and the per-class variant
Outputs (tracks, evaluator caches, RESULTS.json) stay inside this folder.
"""
import hashlib, io, contextlib, json, os, pathlib, pickle, sys, time
import numpy as np

X = pathlib.Path(__file__).resolve().parent
P6 = X.parent / 'phase6'
sys.path.insert(0, str(P6)); sys.path.insert(0, str(X))
assert hashlib.sha256((X / 'PLAN.json').read_bytes()).hexdigest() == (X / 'PLAN_SHA256.txt').read_text().split()[0]
from kitti_common import lockcheck, setup, subset, combine, metrics   # noqa: E402
lockcheck(); dev, ke = setup()
dev.out_dir = lambda split: X / 'outputs/v7' / split
ke.ROOT = X
from tools.v7 import systems   # noqa: E402
import acmot_v7   # noqa: E402
from partition_layer import PartitionPerClass   # noqa: E402

VARIANT = 'PPC'
systems.SYSTEMS[VARIANT] = dict(systems.SYSTEMS['V7f'])


def _gates(dec, n, h):
    """Scalar gate when every passed candidate has the same one (V7f behaviour), else arrays."""
    a = np.broadcast_to(np.asarray(dec.assoc, float), (n,)).copy()
    b = np.broadcast_to(np.asarray(dec.birth, float), (n,)).copy()
    if n == 0:
        return float(np.asarray(dec.assoc).reshape(-1)[0]) if np.size(dec.assoc) else h['assoc'], \
               float(np.asarray(dec.birth).reshape(-1)[0]) if np.size(dec.birth) else h['birth'], None
    if np.all(a == a[0]) and np.all(b == b[0]):
        return float(a[0]), float(b[0]), None
    assert np.array_equal(a, b), 'KITTI host contracts have association = birth'
    return None, None, a


def track_sequence(split, system, det, seq, layer_cls):
    """dev.track_sequence with per-candidate gates passed to the host when they differ."""
    os.chdir(dev.ROOT)
    import cv2
    from types import SimpleNamespace
    from acmot_v7 import HostContract, spec_from_dict
    from adapters.types import Detection
    from tools.run_policy_validation import CachedDetector
    base, ov, tf, floor, botsort = dev.parse(system)
    ocsort = '@trk:ocsort' in system
    if botsort:
        from adapters.trackers.botsort import BoTSORTAdapter as Trk
    else:
        from adapters.trackers.bytetrack import ByteTrackAdapter as Trk
    sp = dev.SPLITS[split]
    cd = CachedDetector(f"{sp['native']}/{det}/{seq}.npz", transform=tf)
    frames = sorted((pathlib.Path(sp['data']) / 'sequences' / seq).glob('*.jpg'))
    if botsort and len(frames) != cd.frames:
        raise SystemExit(f'{seq}: BoT-SORT needs the real frames')
    h = dev.HOST_BYTETRACK
    if ocsort:
        h = dev.HOST_OCSORT
        tr = dev._ocsort_host(h)
    else:
        tr = Trk(high=h['assoc'], low=h['low'], new=h['birth'], buffer=30, match=h['match'], fuse=True)
    layer = layer_cls(spec_from_dict(dict(ov, name=base)), HostContract(**h))
    lines, audit, n_array = [], [], 0
    for i in range(1, cd.frames + 1):
        cd.frame = i
        raw = cd.detect(None, 0.0, None, 736)
        if floor is not None:
            raw = [d for d in raw if d.confidence >= floor]
        b = np.array([[d.x1, d.y1, d.x2, d.y2] for d in raw]).reshape(-1, 4)
        s = np.array([d.confidence for d in raw])
        vis = cd.visual_dict(i)
        dec = layer.step(b, s, vis.get('motion'), classes=[d.class_id for d in raw])
        dets = [Detection(x1=raw[k].x1, y1=raw[k].y1, x2=raw[k].x2, y2=raw[k].y2,
                          confidence=float(v), class_id=raw[k].class_id)
                for k, v in zip(dec.keep, dec.scores)]
        ga, gb, garr = _gates(dec, len(dets), h)
        tr.set_association_tolerance(dec.match)
        if ocsort:
            if garr is None:
                tracks = tr.update([[x.x1, x.y1, x.x2, x.y2, x.confidence] for x in dets], cd.shape, min(ga, gb))
            else:
                n_array += 1
                tr.t.det_thresh = garr.astype(np.float64)
                a = np.asarray([[x.x1, x.y1, x.x2, x.y2, x.confidence] for x in dets], np.float64).reshape(-1, 5)
                out = tr.t.update(a.copy(), cd.shape, cd.shape)
                tracks = [SimpleNamespace(x1=r[0], y1=r[1], x2=r[2], y2=r[3], track_id=int(r[4]), confidence=1.0)
                          for r in out]
            dev._ocsort_classes(tracks, dets, tr)
        else:
            img = cv2.imread(str(frames[i - 1])) if botsort else np.empty(cd.shape + (0,), np.uint8)
            if garr is None:
                tracks = tr.update(dets, cd.shape, association_threshold=ga, birth_threshold=gb,
                                   image=img if botsort else None)
            else:
                n_array += 1
                tr.tracker.args.track_high_thresh = garr.astype(np.float32)
                tr.tracker.args.new_track_thresh = -np.inf
                tracks = tr.update(dets, cd.shape, image=img if botsort else None)
                tr.tracker.args.track_high_thresh = float(h['assoc'])
                tr.tracker.args.new_track_thresh = float(h['birth'])
        layer.observe([[t.x1, t.y1, t.x2, t.y2] for t in tracks], [t.track_id for t in tracks])
        for t in tracks:
            lines.append(f'{i},{t.track_id},{t.x1:.3f},{t.y1:.3f},{t.x2 - t.x1:.3f},'
                         f'{t.y2 - t.y1:.3f},{t.confidence:.6f},{t.class_id},-1,-1\n')
        log = {k: v for k, v in dec.log.items() if not isinstance(v, dict)}
        log['class_regime'] = dec.log.get('class_regime')
        audit.append(dict(log, tracks=len(tracks)))
    return lines, audit, n_array


def track_one(split, system, det, seq):
    dest = dev.out_dir(split) / system / det / f'{seq}.trk.pkl'
    base, ov, tf, floor, botsort = dev.parse(system)
    stamp = dict(code_sha=dev._code_sha(), spec=dict(ov, name=base), transform=tf, floor=floor,
                 botsort=botsort, variant='partition_per_class',
                 layer_sha=hashlib.sha256((X / 'partition_layer.py').read_bytes()).hexdigest())
    if dest.exists() and pickle.load(open(dest, 'rb')).get('v7_stamp') == stamp:
        return pickle.load(open(dest, 'rb')).get('n_array_frames', 0)
    lines, audit, n_array = track_sequence(split, system, det, seq, PartitionPerClass)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(audit=audit, tracks_txt=''.join(lines), v7_stamp=stamp, n_array_frames=n_array),
                open(dest, 'wb'))
    return n_array


# ---------------------------------------------------------------- statistics (as phase6/kitti_c4_core.py)
KEYS = ['HOTA_avg', 'DetA_avg', 'AssA_avg', 'MOTA_avg', 'IDF1_avg', 'FP_sum', 'FN_sum', 'IDS_sum']
SEEDS = [42, 1, 2, 3, 4]


def pool(arr, idx):
    out = {}
    for c in ke.CLASSES:
        def sumfield(section, k):
            a = np.asarray([s[c][section][k] for s in arr]); return np.add.accumulate(a[idx], axis=1)[:, -1]
        tp = sumfield('HOTA', 'HOTA_TP'); fn = sumfield('HOTA', 'HOTA_FN'); fp = sumfield('HOTA', 'HOTA_FP')
        a = np.asarray([s[c]['HOTA']['AssA'] * s[c]['HOTA']['HOTA_TP'] for s in arr])
        aa = np.add.accumulate(a[idx], axis=1)[:, -1] / np.maximum(1., tp)
        da = tp / np.maximum(1, tp + fn + fp)
        ct = sumfield('CLEAR', 'CLR_TP'); miss = sumfield('CLEAR', 'CLR_FN'); false = sumfield('CLEAR', 'CLR_FP')
        ids = sumfield('CLEAR', 'IDSW'); it = sumfield('Identity', 'IDTP')
        v = dict(HOTA=100 * np.sqrt(da * aa).mean(1), DetA=100 * da.mean(1), AssA=100 * aa.mean(1),
                 MOTA=100 * (ct - false - ids) / np.maximum(1., ct + miss),
                 IDF1=100 * it / np.maximum(1., it + .5 * sumfield('Identity', 'IDFP') + .5 * sumfield('Identity', 'IDFN')),
                 FP=false, FN=miss, IDS=ids)
        for k, z in v.items():
            out[k] = out.get(k, 0) + z
    return {k + ('_sum' if k in ('FP', 'FN', 'IDS') else '_avg'): v if k in ('FP', 'FN', 'IDS') else v / 2
            for k, v in out.items()}


def boots(A, B):
    n = len(A); assert n == len(B); idx = np.arange(n)[None, :]; pa, pb = pool(A, idx), pool(B, idx)
    for arr, raw in [(A, pa), (B, pb)]:
        want = combine(ke, arr)
        assert all(abs(float(raw[k][0]) - want[k]) < 1e-7 for k in KEYS)
    res = {}
    for seed in SEEDS:
        idx = np.random.default_rng(seed).integers(0, n, (10000, n)); a, b = pool(A, idx), pool(B, idx); out = {}
        for k in KEYS:
            x = b[k] - a[k]; lo, hi = np.percentile(x, [2.5, 97.5])
            out[k] = dict(diff=float(pb[k][0] - pa[k][0]), ci_lo=float(lo), ci_hi=float(hi),
                          p_le0=float((x <= 0).mean()), p_ge0=float((x >= 0).mean()))
        res[str(seed)] = out
    return res


def holm(rows):
    q = {}
    for seed in SEEDS:
        q[str(seed)] = {}
        for k in KEYS:
            vals = sorted((min(1, 2 * min(x['seeds'][str(seed)][k]['p_le0'], x['seeds'][str(seed)][k]['p_ge0'])), x['name'])
                          for x in rows)
            last = 0.; z = {}
            for i, (pv, name) in enumerate(vals):
                last = min(1, max(last, (len(vals) - i) * pv)); z[name] = {'raw_p': pv, 'holm_p': last, 'significant': last < .05}
            q[str(seed)][k] = z
    return q


# ---------------------------------------------------------------- modes
def test():
    """Equivalence checks; no metric is computed."""
    from tools.run_policy_validation import CachedDetector
    from acmot_v7 import HostContract, V7Layer, spec_from_dict
    g = json.loads((P6 / 'C2_gate.json').read_text())
    spec = spec_from_dict(dict(systems.SYSTEMS['V7f'], name='V7f'))
    report = {'unit': [], 'runner': []}
    for det in ('yolov8', 'rtdetr'):
        for tf in (None, 'scale05'):
            for hname, h in (('bytetrack', dev.HOST_BYTETRACK), ('ocsort', dev.HOST_OCSORT)):
                for seq in ('0000', '0001', '0011', '0019'):
                    cd = CachedDetector(f"{g['cache']}/{det}/{seq}.npz", transform=tf)
                    A, Bl = V7Layer(spec, HostContract(**h)), PartitionPerClass(spec, HostContract(**h))
                    bad = 0; rng = np.random.default_rng(0)
                    for i in range(1, cd.frames + 1):
                        cd.frame = i; raw = cd.detect(None, 0.0, None, 736)
                        b = np.array([[d.x1, d.y1, d.x2, d.y2] for d in raw]).reshape(-1, 4)
                        s = np.array([d.confidence for d in raw]); m = cd.visual_dict(i).get('motion')
                        one = [0] * len(raw)
                        da, dbb = A.step(b, s, m, classes=one), Bl.step(b, s, m, classes=one)
                        same = (np.array_equal(da.keep, dbb.keep) and np.array_equal(da.scores, dbb.scores)
                                and np.all(np.asarray(dbb.assoc) == da.assoc) and np.all(np.asarray(dbb.birth) == da.birth)
                                and da.match == dbb.match)
                        bad += not same
                        k = min(5, len(da.keep)); tb = b[da.keep][:k]; ids = np.arange(k)
                        A.observe(tb, ids); Bl.observe(tb, ids)
                    report['unit'].append(dict(det=det, tf=tf, host=hname, seq=seq, frames=cd.frames, mismatches=bad))
    # runner: V7f through this runner (scalar gates) gives the standard runner's tracks
    for det in ('yolov8', 'rtdetr'):
        for system in ('V7f', 'V7f@t:scale05@trk:ocsort', 'V7f@trk:botsort'):
            for seq in ('0001', '0019'):
                l1, _, _ = dev.track_sequence('kitti', system, det, seq)
                l2, _, n_arr = track_sequence('kitti', system, det, seq, acmot_v7.V7Layer)
                report['runner'].append(dict(det=det, system=system, seq=seq, identical=l1 == l2, array_frames=n_arr))
    ok = all(r['mismatches'] == 0 for r in report['unit']) and all(r['identical'] for r in report['runner'])
    report['passed'] = ok
    (X / 'TESTS.json').write_text(json.dumps(report, indent=1) + '\n')
    print('TESTS', 'PASS' if ok else 'FAIL', flush=True)
    return ok


def run():
    rep = json.loads((X / 'TESTS.json').read_text()); assert rep['passed'], 'tests not passed'
    c4 = {x['name']: x for x in json.loads((P6 / 'C4_core_results.json').read_text())['conditions']}
    rows, t0 = [], time.monotonic()
    out = X / 'RESULTS.json'
    for det in ('yolov8', 'rtdetr'):
        for host, suf in [('bytetrack', ''), ('ocsort', '@trk:ocsort'), ('botsort', '@trk:botsort')]:
            for tf in ('identity', 'scale05'):
                tr = '' if tf == 'identity' else '@t:scale05'
                ref, var = 'V7f' + tr + suf, VARIANT + tr + suf
                name = f'{det}/{host}/{tf}/partition_per_class'; st = time.monotonic()
                subset(ke, host)
                for s in ke.seqs():
                    dev.track_one(('kitti', ref, det, s))
                A = ke.evaluate(det, ref)
                stored = c4[f'{det}/{host}/{tf}/V7f_vs_Native']['metrics']['pooled']
                got = combine(ke, A)
                diff = {k: abs(got[k] - stored[k]) for k in KEYS}
                if max(diff.values()) > 1e-6:
                    rows.append(dict(name=name, status='STOP_REFERENCE_MISMATCH', diff=diff))
                    out.write_text(json.dumps({'plan_sha256': (X / 'PLAN_SHA256.txt').read_text().split()[0], 'rows': rows}, indent=1, default=float) + '\n')
                    print('STOP reference mismatch', name, diff, flush=True); sys.exit(2)
                n_arr = sum(track_one('kitti', var, det, s) for s in ke.seqs())
                B = ke.evaluate(det, var)
                aud = [a for s in ke.seqs() for a in pickle.load(open(dev.out_dir('kitti') / var / det / f'{s}.trk.pkl', 'rb'))['audit']]
                mixed = sum(1 for a in aud if a.get('class_regime') and len(set(a['class_regime'].values())) > 1)
                regs = [a['regime'] for a in aud]
                row = dict(name=name, detector=det, host=host, transform=tf, reference=ref, variant=var, status='PASS',
                           reference_check=dict(max_abs_diff=max(diff.values())), sequences=len(ke.seqs()),
                           frames=len(aud), frames_with_per_candidate_gates=n_arr, frames_with_mixed_class_modes=mixed,
                           pooled_mode_noisy_frac=float(np.mean([r == 'noisy' for r in regs])) if regs else None,
                           metrics=metrics(ke, B), reference_metrics=metrics(ke, A), seeds=boots(A, B),
                           seconds=time.monotonic() - st)
                rows.append(row)
                print('CELL', name, round(row['seeds']['42']['HOTA_avg']['diff'], 3), flush=True)
                out.write_text(json.dumps({'plan_sha256': (X / 'PLAN_SHA256.txt').read_text().split()[0], 'rows': rows}, indent=1, default=float) + '\n')
    res = {'plan_sha256': (X / 'PLAN_SHA256.txt').read_text().split()[0], 'rows': rows, 'holm': holm(rows),
           'lock': lockcheck(), 'seconds': time.monotonic() - t0}
    out.write_text(json.dumps(res, indent=1, default=float) + '\n')
    print('DONE', len(rows), flush=True)


if __name__ == '__main__':
    {'test': test, 'run': run}[sys.argv[1]]()
