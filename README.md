# SCL: a training-free self-calibrating control layer for multi-object trackers

This repository contains the code for the paper

> A. G. Ismail, T. A. Mahmoud and M. S. Mohamed, *Training-Free Self-Calibrating Control Layer for
> Heterogeneous Multi-Object Trackers*, The Visual Computer (under revision).

SCL sits between a frozen detector and a frozen tracker (the host). For every frame it reads the
detector's candidates, the host's four published settings (association threshold, birth threshold,
low-score floor and match tolerance) and one image-motion cue, and decides which candidates, scores,
score gates and match tolerance the host receives. It needs no training and no change to the host's
code or weights. The same frozen configuration is used for every host in the paper.

In the code the layer is called `V7Layer` (file `acmot_v7.py`), and the frozen configuration used in
the paper is the system `V7f`. `NATIVE` or `BASELINE` in result files means the unmodified host.

## Contents

| Path | What it is |
|---|---|
| `acmot_v7.py` | The layer: stream statistics, clean/noisy mode, operating point, duplicate handling, score handling and the motion-conditioned match tolerance. |
| `online_calibration.py` | Causal running statistics and the nested Otsu split used by the layer. |
| `configs/universal_acmot_policy_v7.json` | The frozen configuration (every field of the layer's specification). |
| `tools/v7/systems.py` | Registry of named configurations and the `<base>@<option>` parser used by all runners. |
| `adapters/` | Detector adapters (YOLOv8, RT-DETR and others) and tracker adapters (ByteTrack, BoT-SORT). |
| `tools/v7/dev.py` | Runner for cached detections (VisDrone, KITTI and UAVDT splits). |
| `tools/v7/external/` | Host drivers for ByteTrack, SparseTrack, BoostTrack, Hybrid-SORT and PD-SORT on MOT17. |
| `tools/v7/recent/` | Drivers and the TrackEval wrapper for the recent external trackers. |
| `tools/v7/kitti/kitti_eval.py` | KITTI tracking evaluation (TrackEval `Kitti2DBox`). |
| `tools/v7/mot17_eval_v7.py`, `tools/v7/bootstrap.py` | MOT17 evaluation and the paired sequence bootstrap. |
| `tools/v7/benchmark.py` | Runtime of host and host + SCL on one device. |
| `experiments/revision/` | Scripts, plans and result records of the analyses added in the revision (see below). |
| `tests/` | Unit tests of the layer and of the bootstrap. |

## Installation

Tested with Python 3.12 on macOS (Apple silicon).

```bash
git clone <this repository> scl && cd scl
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # pick the build for your platform first
pip install -r requirements.txt
```

All metrics in the paper come from TrackEval at commit `12c8791`:

```bash
git clone https://github.com/JonathonLuiten/TrackEval third_party/TrackEval
git -C third_party/TrackEval checkout 12c8791
export ACMOT_TRACKEVAL=$PWD/third_party/TrackEval
```

Run the tests from the repository root:

```bash
python -m pytest -q tests
```

Two tests replay a cached VisDrone detection stream (`outputs/det_cache_val_native/`); they are
skipped when that cache is not present. If another installed package named `tools` hides the
repository's `tools/` folder, run a script through the small wrapper
`experiments/revision/phase1/namespace_wrapper.py`, for example
`ACMOT_ROOT=$PWD python experiments/revision/phase1/namespace_wrapper.py tools/v7/mot17_eval_v7.py ...`.

## Using the layer with your own tracker

```python
import json
import numpy as np
from acmot_v7 import HostContract, V7Layer, motion_cue, spec_from_dict

spec = spec_from_dict(json.load(open("configs/universal_acmot_policy_v7.json"))["spec"])
host = HostContract(assoc=0.6, birth=0.7, low=0.1, match=0.8)   # the tracker's published settings
layer = V7Layer(spec, host)

prev = None
for image in frames:
    boxes, scores, classes = detector(image)        # xyxy boxes and raw scores at the detector's floor
    motion, prev = motion_cue(image, prev)
    d = layer.step(boxes, scores, motion=motion, classes=classes)
    # pass boxes[d.keep] with scores d.scores to the tracker, using d.assoc and d.birth as its
    # score thresholds; d.match is the adapter's matching tolerance, and its conversion to a
    # native tracker parameter is host-specific (Table 3(b) of the paper)
    tracks = tracker.update(boxes[d.keep], d.scores, d.assoc, d.birth, d.match)
    layer.observe(track_boxes, track_ids)            # the tracker's output for this frame
```

`tools/v7/external/mot17_bytetrack_v7.py` is a complete, short host driver that follows this pattern.

## Data

The datasets are public and are not redistributed here: MOT17, KITTI tracking (training split),
UAVDT, VisDrone2019-MOT and DanceTrack. The runners read their locations from environment variables,
for example `ACMOT_EXT` (external trackers and their published detections), `ACMOT_KITTI`,
`ACMOT_MOT17_GT` and `ACMOT_TRACKEVAL`; the defaults are relative to the repository (`data/`,
`external/`, `third_party/`). For MOT17 the published YOLOX-X detections of SparseTrack and
BoostTrack are used; KITTI, UAVDT and DanceTrack detections are produced with YOLOv8n and RT-DETR-L
(Ultralytics 8.3.200) through the detector adapters.

The third-party trackers are used from their official repositories at the commits named in each
driver's header; their code is not included here.

## Reproducing the results

`REPRODUCE.md` gives a command sequence, checked from a fresh copy, that reproduces the MOT17 rows
of Table 7 with their expected values, and explains what the archived scripts below need.

Every comparison is paired (same detections and host, layer off and on), and every interval is the
paired sequence bootstrap with 10,000 resamples and seed 42.

| Paper | Code |
|---|---|
| Tables 5 and 7 (MOT17 hosts) | `tools/v7/external/*_v7.py --system V7f` and `--system BASELINE`, then `tools/v7/mot17_eval_v7.py --boot <runs> <A> <B>` |
| Table 6 (development steps) | `tools/v7/dev.py` with the configurations registered in `tools/v7/systems.py` |
| Table 8 (KITTI) | `V7_SPLIT=kitti python tools/v7/dev.py track ...`, then `tools/v7/kitti/kitti_eval.py --boot <det> <A> <B>`; revision run `experiments/revision/phase6/kitti_c4_core.py` |
| Table 9 (changed detector scores) | `experiments/revision/phase1/reproduce_matrix.py`, `experiments/revision/phase1/reproduce_calib.py` |
| Table 10 (adaptive-threshold baselines, Adaptive ByteTrack) | `experiments/revision/phase6/kitti_c4_core.py`, `experiments/revision/phase5/adaptive_mot17.py` |
| Table 12 (component ablation) | `experiments/revision/phase4/ablation_mot17.py`, `ablation_partitions.py`, `export_tables.py` |
| Table 13 (unseen trackers and held-out data) | `tools/v7/recent/` with `tools/v7/recent/te_eval.py`; UAVDT `experiments/revision/phase3/replay_e56_local.py`; DanceTrack `experiments/revision/Data_S16_*` and `Data_S20_*` |
| Table 14 (quantile mapping) | `experiments/revision/phase1/c2_quantile_control.py`, `loso_sanity.py`, `experiments/revision/phase6/kitti_c4_qm.py` |
| Table 15 and Table S8 (runtime) | `tools/v7/benchmark.py`, `experiments/revision/phase4/mac_benchmark_*` |
| Table S1 (Holm-adjusted decisions) | `experiments/revision/phase4/multiplicity_seeds.py` |
| Table S4 (input and motion-cue diagnostics) | `experiments/revision/phase7_failure/failure_diagnostics.py` |
| Data S14 to S22 | `experiments/revision/Data_S14_*` to `Data_S22_*`; S14 to S21 each with its plan, scripts, logs and `RESULTS.json` |
| Table 12, per-class partition row | `experiments/revision/Data_S21_per_class_partition_KITTI/` |

The scripts in `experiments/revision/` are kept as they were run. Machine-specific locations in them
are written as `<REPO>`, `<PROJECTS>`, `<WORK>` and `<HOME>`; replace these with your own paths
before running. Some of them read intermediate files (detection caches, per-frame tracks) that are
not included because of their size; the plan files name their sources and checksums.

## Checksums

`CHECKSUMS.sha256` lists every file in this release. The layer, its frozen configuration and the
configuration registry are byte-identical to the versions used for the paper:

```
98d90fac222e35373a362ce4f279030ac87a82f909a261ff376324be74604bcb  acmot_v7.py
cc03302526ea589ce4f7fc183ae2de267323321a24d860af65183ded6ce17dcb  online_calibration.py
c2b3a0f76594b3ff70b04868e5adc025e2c1c79e54e7958e51c1c76eeef6e5dd  configs/universal_acmot_policy_v7.json
4dd099cc91f76eb2eb39c0fd9191694b797cd8f4e036f9e7391dee9c7cc79edd  tools/v7/systems.py
```

## Citation

Please cite the paper above if you use this code. A BibTeX entry will be added on publication.

## License

MIT, see `LICENSE`. Datasets, detector weights and third-party trackers keep their own licenses.
