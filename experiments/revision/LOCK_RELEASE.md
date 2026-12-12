# Locked files and this repository

`LOCK_BEFORE.json` lists the twelve source files whose sha256 the Data S16 and S20 scripts checked
before they ran, as they stood in the original project tree. This table states how each file in the
released code (https://github.com/a7medgouda1/SCL-MOT) relates to that record.

| File | In the released code |
|---|---|
| `acmot_v7.py` | byte-identical |
| `online_calibration.py` | byte-identical |
| `configs/universal_acmot_policy_v7.json` | byte-identical |
| `tools/v7/systems.py` | byte-identical |
| `tools/v7/bootstrap.py` | byte-identical |
| `tools/v7/dev.py` | one comment line reworded; no code change |
| `tools/v7/external/boosttrack_v7.py` | default of `ACMOT_EXT` is `external` instead of a local folder |
| `tools/v7/external/sparsetrack_v7.py` | default of `ACMOT_EXT` is `external` instead of a local folder |
| `tools/v7/external/mot17_bytetrack_v7.py` | default of `ACMOT_EXT` is `external` instead of a local folder |
| `tools/v7/kitti/kitti_eval.py` | default of `ACMOT_TRACKEVAL` is `third_party/TrackEval` instead of a local folder |
| `acmot_sci.py` | not included; not imported by the layer, the drivers or the Data S16 and S20 scripts |
| `research/V7_POLICY_LOCK.json` | not included; the test `tests/test_v7_adaptive_layer.py` checks the frozen hashes instead |

With every environment variable set, as in `REPRODUCE.md`, the changed defaults are not read.
