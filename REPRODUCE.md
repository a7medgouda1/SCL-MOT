# Reproducing the results

This guide separates two kinds of material:

- **Reproducible workflow.** The commands in section 1 run from a clean copy of this repository and
  reproduce the MOT17 rows of Table 7 for ByteTrack (official setting) and OC-SORT on the SparseTrack
  detections. They were checked by running them from a fresh copy; the expected values below are the
  values that run printed.
- **Archived analysis scripts.** The folders in `experiments/revision/` are kept exactly as they were
  run, with machine-specific locations written as `<REPO>`, `<PROJECTS>`, `<WORK>` and `<HOME>`. They
  document what was run and read intermediate records that are not included because of their size.
  Section 3 explains what they need.

## 1. MOT17 val-half: ByteTrack (official) and OC-SORT, with and without SCL

Inputs (not redistributed here):

| Variable | What it must point to |
|---|---|
| `ACMOT_EXT` | a folder holding `data_mirror/MOT17/annotations/val_half.json`, the detections released with SparseTrack as `runs/sparsetrack_A_official/published_detections.pkl`, the OC-SORT repository as `OC_SORT/` (commit `8462e7e`) and the val-half ground truth released with BoostTrack as `BoostTrack/results/gt/MOT17-val/` |
| `ACMOT_TRACKEVAL` | TrackEval at commit `12c8791` |
| `ACMOT_MOT17_GT` | `$ACMOT_EXT/BoostTrack/results/gt` |

```bash
export ACMOT_ROOT=$PWD ACMOT_EXT=/path/to/external ACMOT_TRACKEVAL=/path/to/TrackEval
export ACMOT_MOT17_GT=$ACMOT_EXT/BoostTrack/results/gt YOLO_OFFLINE=true
NW=experiments/revision/phase1/namespace_wrapper.py   # needed only if another package named "tools" is installed
for host in official ocsort; do
  for sys in BASELINE V7f; do
    python $NW tools/v7/external/mot17_bytetrack_v7.py --system $sys --stream st --host $host \
        --name ${host}_st_${sys} --root runs/mot17
  done
done
python $NW tools/v7/mot17_eval_v7.py runs/mot17 official_st_BASELINE official_st_V7f ocsort_st_BASELINE ocsort_st_V7f
python $NW tools/v7/mot17_eval_v7.py --boot runs/mot17 ocsort_st_BASELINE ocsort_st_V7f
```

Expected output of the evaluation (Table 7):

| Run | HOTA | MOTA | IDF1 | IDS | FP | FN | AssA | DetA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `official_st_BASELINE` | 67.698 | 77.604 | 79.471 | 214 | 2592 | 9263 | 69.56 | 66.43 |
| `official_st_V7f` | 67.684 | 77.662 | 79.440 | 218 | 2622 | 9198 | 69.48 | 66.48 |
| `ocsort_st_BASELINE` | 66.428 | 74.672 | 78.052 | 211 | 1303 | 12135 | 68.97 | 64.38 |
| `ocsort_st_V7f` | 67.041 | 75.940 | 78.708 | 203 | 2198 | 10565 | 69.42 | 65.19 |

The paired bootstrap for OC-SORT (10,000 sequence resamples, seed 42) gives a HOTA change of
+0.613 [+0.363, +1.241] (Table S2b: +0.61 [+0.36, +1.24]).

The same driver runs the library ByteTrack setting (`--host ultra`), the BoostTrack detections
(`--stream bt`) and the score changes of Table 9 (for example `--system V7f@t:scale05`).

## 2. The layer on its own

`python -m pytest -q tests` checks the layer, the bootstrap and the sha256 of the frozen files.
`configs/universal_acmot_policy_v7.json` holds every field of the frozen configuration.

## 3. Archived analysis scripts (Data S14 to S22)

- `experiments/revision/LOCK_BEFORE.json` is the manifest of locked source hashes that the Data S16
  and S20 scripts check before they run. It records the original project tree. In this repository
  five of the twelve files are byte-identical, five differ in one line (a default data location in
  four, a comment in one), and two (`acmot_sci.py`, `research/V7_POLICY_LOCK.json`) are not included; see
  `experiments/revision/LOCK_RELEASE.md`. The lock check in those scripts therefore fails here by
  design; it protected the original runs from edits made after their plans were written.
- Each `Data_S*` folder holds its written plan with the plan hash (except Data S22, a diagnostic
  without a plan), its scripts, logs and `RESULTS.json`. Their inputs (detection caches, per-frame
  tracks) are named with their sources and checksums in the plans.
- `Data_S21_per_class_partition_KITTI` is the controlled comparison of per-class against pooled
  partition estimation (Sect. 5.5, Table 12). Before any metric, its tests check that the variant
  with a single class reproduces the frozen layer exactly, and its runner stops if the reference arm
  does not reproduce the stored metrics of the frozen layer.
