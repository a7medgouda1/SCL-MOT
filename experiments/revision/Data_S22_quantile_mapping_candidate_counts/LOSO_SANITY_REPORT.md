# LOSO sanity checks (unshifted MOT17 validation streams)

Unshifted only. Rolling source contains candidates from preceding 10 frames of target sequence; expanding source all preceding frames from same sequence, reset at sequence start. Reference is all unshifted scores from six other sequences of same stream, candidate-weighted. Source tie midrank = first zero-based index +(count-1)/2. Scale to reference index r*(Nref-1)/max(1,Nsource-1). Linear interpolation over sorted reference scores; then interpolate current scores between unique sorted source knots and their mapped values; tails clipped. If history empty, current scores unchanged. Source singleton maps to minimum reference. No GT used in mapping. Float32 for BoostTrack, float64 other hosts. GT count uses category 1, conf>0 in original val-half annotations. Counts above assoc threshold include all raw emitted boxes before host filtering, including BoostTrack before internal confidence boosting. No labels used for selection.

All four hosts complete. No paper edits.

## ByteTrack (official setting)

Association threshold: 0.6.

| Sequence | Baseline HOTA | Rolling HOTA | Expanding HOTA | Candidates/frame before | Rolling | Expanding | GT/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02-FRCNN | 47.259845 | 33.515889 | 35.631932 | 22.451505 | 49.769231 | 47.903010 | 33.043478 |
| MOT17-04-FRCNN | 79.270303 | 53.454459 | 52.121661 | 44.305344 | 19.505725 | 18.872137 | 46.141221 |
| MOT17-05-FRCNN | 63.602547 | 51.440065 | 52.741605 | 6.782297 | 10.944976 | 10.614833 | 8.031100 |
| MOT17-09-FRCNN | 64.863150 | 55.090589 | 55.311830 | 8.896947 | 6.442748 | 5.717557 | 10.988550 |
| MOT17-10-FRCNN | 53.016626 | 50.940296 | 48.334519 | 14.024540 | 21.963190 | 23.248466 | 18.168712 |
| MOT17-11-FRCNN | 66.061174 | 60.536029 | 65.159444 | 9.135857 | 9.334076 | 9.278396 | 10.060134 |
| MOT17-13-FRCNN | 60.592028 | 57.209192 | 56.086432 | 7.085561 | 6.336898 | 5.791444 | 8.438503 |

Pooled HOTA (baseline / rolling / expanding): 67.697684 / 49.740540 / 49.768425

## ByteTrack (ultralytics setting)

Association threshold: 0.25.

| Sequence | Baseline HOTA | Rolling HOTA | Expanding HOTA | Candidates/frame before | Rolling | Expanding | GT/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02-FRCNN | 42.435285 | 34.960982 | 32.500786 | 33.287625 | 55.133779 | 53.284281 | 33.043478 |
| MOT17-04-FRCNN | 78.475728 | 57.284961 | 55.096279 | 46.992366 | 24.721374 | 23.711832 | 46.141221 |
| MOT17-05-FRCNN | 64.575013 | 45.623114 | 44.592565 | 7.672249 | 12.753589 | 12.624402 | 8.031100 |
| MOT17-09-FRCNN | 64.435828 | 56.692159 | 57.505343 | 9.530534 | 7.538168 | 6.977099 | 10.988550 |
| MOT17-10-FRCNN | 53.608846 | 48.772060 | 47.021694 | 17.920245 | 25.447853 | 26.383436 | 18.168712 |
| MOT17-11-FRCNN | 64.900319 | 63.630993 | 64.093358 | 10.890869 | 10.873051 | 11.267261 | 10.060134 |
| MOT17-13-FRCNN | 58.450886 | 56.216388 | 56.618690 | 8.251337 | 7.350267 | 6.874332 | 8.438503 |

Pooled HOTA (baseline / rolling / expanding): 66.000124 / 51.079766 / 49.632177

## OC-SORT

Association threshold: 0.6.

| Sequence | Baseline HOTA | Rolling HOTA | Expanding HOTA | Candidates/frame before | Rolling | Expanding | GT/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02-FRCNN | 43.861777 | 35.100204 | 35.696546 | 22.451505 | 49.769231 | 47.903010 | 33.043478 |
| MOT17-04-FRCNN | 78.798510 | 43.713524 | 42.922842 | 44.305344 | 19.505725 | 18.872137 | 46.141221 |
| MOT17-05-FRCNN | 58.073402 | 54.758698 | 55.970612 | 6.782297 | 10.944976 | 10.614833 | 8.031100 |
| MOT17-09-FRCNN | 64.103450 | 47.644549 | 44.509976 | 8.896947 | 6.442748 | 5.717557 | 10.988550 |
| MOT17-10-FRCNN | 53.181328 | 49.693213 | 48.116746 | 14.024540 | 21.963190 | 23.248466 | 18.168712 |
| MOT17-11-FRCNN | 63.041562 | 58.454725 | 62.505110 | 9.135857 | 9.334076 | 9.278396 | 10.060134 |
| MOT17-13-FRCNN | 58.032369 | 53.002095 | 50.903199 | 7.085561 | 6.336898 | 5.791444 | 8.438503 |

Pooled HOTA (baseline / rolling / expanding): 66.427864 / 45.781059 / 45.638274

## BoostTrack online

Association threshold: 0.6.

| Sequence | Baseline HOTA | Rolling HOTA | Expanding HOTA | Candidates/frame before | Rolling | Expanding | GT/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02-FRCNN | 44.669882 | 38.173598 | 38.352288 | 22.451505 | 38.588629 | 38.240803 | 33.043478 |
| MOT17-04-FRCNN | 79.359761 | 68.500184 | 65.148026 | 44.305344 | 31.158397 | 29.204198 | 46.141221 |
| MOT17-05-FRCNN | 61.895409 | 58.553122 | 58.863926 | 6.782297 | 6.516746 | 6.332536 | 8.031100 |
| MOT17-09-FRCNN | 65.100665 | 57.513757 | 57.106671 | 8.896947 | 7.366412 | 7.339695 | 10.988550 |
| MOT17-10-FRCNN | 56.961042 | 56.266064 | 58.263936 | 14.024540 | 16.665644 | 17.312883 | 18.168712 |
| MOT17-11-FRCNN | 69.198770 | 66.715582 | 69.216466 | 9.135857 | 9.028953 | 8.674833 | 10.060134 |
| MOT17-13-FRCNN | 67.011843 | 62.978663 | 62.098968 | 7.085561 | 6.831551 | 6.475936 | 8.438503 |

Pooled HOTA (baseline / rolling / expanding): 68.492026 / 60.387382 / 59.223368

