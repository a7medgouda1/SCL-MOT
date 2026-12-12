# AdapTrack on halved scores: why no GPU run was needed

Written before any AdapTrack metric on halved scores was computed.

The verified AdapTrack release (same files as the original-score T4 run,
VERIFIED_RELEASE.json) drops every detection whose confidence is below
`opt.conf_thresh` before the tracker sees it:

- `3. AdapTrack/opts.py`: `opt.conf_thresh = 0.6 if opt.dataset == 'MOT17' else 0.4`
- `3. AdapTrack/track.py`: `if confidence < opt.conf_thresh:` -> the row is skipped
  (no Detection object, no track birth, no association).

Under the plan's condition every score becomes 0.5 * clip(s, 1e-6, 1 - 1e-6) <= 0.5,
which is below 0.6. So in every frame of the seven sequences AdapTrack receives no
detection, starts no track and writes no row, whatever the ReID features are; AFLink
and interpolation then have no tracklet to link. The output is therefore fully
determined by the code path, and the GPU run (T4, as in the original-score run)
would only re-run feature extraction whose result cannot reach the tracker.

What check_and_eval.py does instead:
1. verifies the release files against VERIFIED_RELEASE.json (sha256);
2. verifies the two quoted lines are present in opts.py and track.py;
3. loads the same published detections (det_sha in PLAN.json), applies the halving,
   and counts candidates at or above 0.6 per sequence (must be 0 for the argument);
4. writes the resulting empty prediction file per sequence and scores it with the
   pinned TrackEval, exactly as for ConfTrackHalved.

Deviation from PLAN.json: the AdapTrack arm is executed as this code-path check plus
evaluation of its determined (empty) output, not as a T4 run. No other change.
