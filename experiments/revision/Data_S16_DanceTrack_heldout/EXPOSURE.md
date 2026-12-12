# DanceTrack exposure check (written before the run)

Question: was DanceTrack used to develop or select anything in SCL (V7f)?

Checked from git history and the result folders:

- The V7f configuration was frozen at tag 488df9a (2026-09-28 16:25 UTC).
- `git log --all -i -G dancetrack` before the tag finds only text mentions (488df9a, 43fdbe7, c0d824e, 8272014, ba031fc): tables listing the benchmarks other trackers report, and notes that DanceTrack frames were unreachable in that environment. No DanceTrack data, detections, labels or results were added or used before the tag.
- Every commit that uses DanceTrack data is dated 2026-09-28/29 after that tag (first: 1d9a10a, 21:11 UTC). They add the external-tracker transfer runs (C-TWiX and TrackTrack with the frozen V7f; results in research/final/recent/ctwix and research/final/recent/tracktrack, e.g. TrackTrack -0.012 HOTA).
- No DanceTrack data, result or script appears in the SCL development records (VisDrone val-7 early development, MOT17 val-half final development, KITTI development).
- DanceTrack test ground truth is not public (server evaluation only), so the val split is used.

Conclusion: DanceTrack val is held-out for SCL development and for the three host settings used here (they were never run on DanceTrack). It is not unseen by the project, because the same frozen SCL was already reported on it with two external trackers. The manuscript must say this.
