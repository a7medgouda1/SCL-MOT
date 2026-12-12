# Noisy-mode sensitivity of W and the rescue increment (R1.3), Colab

Plan: PLAN.json (SHA-256 in PLAN_SHA256.txt, written before any run). Results: colab/result/RESULTS.json, RUN.log, outputs/.

Run: Google Colab A100-SXM4-40GB VM (H100 not available on the account; A100 allocated on the second attempt), 2026-12-11 02:21-03:30 UTC. Hosts run on the VM CPU. Locks 12/12 before and after. Equivalence check passed (W=10 and increment 0.001 reproduce frozen V7f tracks byte for byte on yolov8/ocsort, 21 sequences). All 8,008 KITTI frames fetched on the VM matched the Mac SHA-256 manifest.

Deviations from the Mac environment: Python 3.13.18 on the VM (Mac 3.12.16); pinned packages as in PLAN.json. Frozen V7f reproduced the Mac phase6 HOTA exactly for ByteTrack and OC-SORT; for BoT-SORT it was 0.197 (YOLOv8n) and 0.363 (RT-DETR-L) HOTA lower on the VM (BoT-SORT uses OpenCV camera-motion compensation on the frames). As pre-registered, every contrast is against the frozen run on the same VM.

Summary (24 comparisons, Holm over 24, n = 21 sequences, 20 for BoT-SORT):
- W = 5 or 20 instead of 10: HOTA changed by -0.47 to +0.56; none significant after Holm (smallest adjusted p 0.552). IDS changed by -20 to +18.
- Rescue increment 0.0005 or 0.005 instead of 0.001: HOTA change 0.00 in all 12 comparisons (identical pooled metrics); the rescue step was exercised (about 2,300 to 3,600 rescued candidates per OC-SORT cell, 3 to 13 in the other cells).
- Post hoc, exploratory; frozen values unchanged.
