# ConfTrack under cubed scores (R1.5), Colab

Plan: PLAN.json (SHA-256 in PLAN_SHA256.txt, written before any run). Results: colab/result/RESULTS.json, per-sequence result JSONs, logs and prediction files.

Run: Google Colab NVIDIA L4 VM, 2026-12-11 02:33-02:51 UTC (H100 not available on the account; A100 and G4 refused or at capacity at launch). ConfTrack FP32, torch 2.14.1+cu130, Colab default numpy 2.4.6 and OpenCV 4.14.0. The ByteTrack arms are the stored phase1 records (no rerun), as planned.

Device check: ConfTrack on original scores on the L4 gave 70.750 HOTA, identical to the earlier MPS run (difference 0.000).

Summary (seven MOT17 val-half sequences, n = 7):
- Cubed scores: ByteTrack with SCL 65.81 HOTA, ConfTrack 65.77, native ByteTrack 60.92.
- Primary: SCL minus ConfTrack = +0.03 [-1.41, +3.86] (paired sequence bootstrap, 10,000 draws, seed 42).
- Native ByteTrack minus ConfTrack = -4.85 [-10.77, -3.00].
- HOTA kept relative to original scores: ByteTrack with SCL 97.2%, ConfTrack 93.0%, native ByteTrack 90.0%.
- On original scores ConfTrack led ByteTrack with SCL by 3.07 HOTA; under cubed scores the two are level. ConfTrack keeps far fewer identity switches (87 vs 250).
- AdapTrack was not run in this check.
