# Per-class partition only (KITTI): results

Plan: `PLAN.json` (sha256 in `PLAN_SHA256.txt`), written before any metric. Variant PPC changes only
how the partitions are estimated: each class keeps its own window, splits, confident share and mode,
which set the gates, background cut, remapping branch and recovery thresholds of its own candidates.
Duplicate handling, motion tolerance and the remap memory stay keyed to the pooled stream, as in V7f.

Checks before metrics: `TESTS.json` (single-class variant equals V7f on 32 stream/host combinations,
16,264 frames, 0 mismatches; runner equals the standard runner on 12 runs), `TESTS_ARRAY_PATH.json`
(per-candidate host gates with equal values give identical tracks). Each cell's reference arm
reproduced the stored V7f metrics (max abs difference 0.0). Lock: 12/12 files unchanged.

HOTA (mean of car and pedestrian), PPC minus V7f, paired sequence bootstrap (10,000, seed 42),
Holm over the 12 cells. KITTI training, n = 21 (BoT-SORT 20).

| Detector | Host | Scores | HOTA [95% CI] | MOTA | FP | IDS | Holm (seed 42) | Holm, seeds 1-4 |
|---|---|---|---|---:|---:|---:|---|---|
| YOLOv8n | ByteTrack | original | -0.35 [-1.20, +0.62] | -1.04 | +636 | +45 | no | no |
| YOLOv8n | ByteTrack | halved | -2.00 [-4.32, -0.11] | -2.18 | -430 | -12 | no | no |
| YOLOv8n | OC-SORT | original | -0.47 [-1.64, +0.25] | -2.68 | +806 | +12 | no | no |
| YOLOv8n | OC-SORT | halved | -0.77 [-1.31, -0.25] | -2.14 | +642 | +31 | no | no |
| YOLOv8n | BoT-SORT | original | -0.14 [-0.91, +0.58] | -1.04 | +592 | +33 | no | no |
| YOLOv8n | BoT-SORT | halved | -1.77 [-4.08, +0.68] | -1.76 | -152 | +2 | no | no |
| RT-DETR-L | ByteTrack | original | -2.44 [-6.31, -0.96] | -16.31 | +4183 | +39 | yes | yes (4/4) |
| RT-DETR-L | ByteTrack | halved | -2.45 [-5.89, -0.95] | -12.72 | +1937 | -18 | yes | yes (4/4) |
| RT-DETR-L | OC-SORT | original | -1.22 [-4.64, +0.13] | -8.94 | +2280 | +33 | no | no |
| RT-DETR-L | OC-SORT | halved | -1.50 [-4.38, -0.35] | -8.86 | +1948 | +22 | yes (p = 0.049) | seed 1 only |
| RT-DETR-L | BoT-SORT | original | -2.36 [-6.42, -0.83] | -16.63 | +4285 | +53 | yes | yes (4/4) |
| RT-DETR-L | BoT-SORT | halved | -1.91 [-5.69, -0.14] | -14.20 | +2761 | +34 | no | no |

Per-class partitioning lowered HOTA in all 12 cells (0.14 to 2.45 points). Frames whose classes were
in different modes: 2,386 to 4,939 per cell. All eight metrics with intervals are in `RESULTS.json`.
