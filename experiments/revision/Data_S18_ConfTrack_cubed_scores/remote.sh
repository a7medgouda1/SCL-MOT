#!/bin/bash
# Runs on the Colab VM after the bundle is unpacked at / (same absolute paths as the Mac).
set -uo pipefail
export HOME=<HOME>
B="<PROJECTS>"
cd "$B/Universal-ACMOT"
export ACMOT_ROOT="$PWD" ACMOT_EXT="$B/acmot_external" ACMOT_TRACKEVAL="$B/CUE_SELECTION/cue_ablation_tools/TrackEval"
export ACMOT_MOT17_GT="$ACMOT_EXT/BoostTrack/results/gt" PYTHONPATH="$PWD:$B/CUE_SELECTION/cue_ablation_tools/TrackEval" PYTHONDONTWRITEBYTECODE=1
R=research/final/revision_tvc_2026_12; X=$R/extra_conftrack_pow3_colab_20261211_v1
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
log "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) expected=${ACMOT_EXPECTED_GPU:-?}"
python3 -m pip install -q cython yacs termcolor gdown lap 2>&1 | tail -1
python3 -m pip install -q cython_bbox 2>&1 | tail -1
python3 -c "import torch,numpy,cv2;print('versions torch',torch.__version__,'cuda',torch.version.cuda,'numpy',numpy.__version__,'cv2',cv2.__version__)"
for s in MOT17-02-FRCNN MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN; do
  for t in orig pow3; do
    python3 $R/phase1/namespace_wrapper.py $X/run_one.py --run cuda $s $t > $X/${t}_$s.log 2>&1
    echo "exit $?" >> $X/${t}_$s.log; log "$s $t: $(grep -E 'HOTA|Error|exit' $X/${t}_$s.log | tail -2 | tr '\n' ' ')"
  done
done
python3 $R/phase1/namespace_wrapper.py $X/aggregate.py > $X/AGGREGATE_RUN.log 2>&1; echo "exit $?" >> $X/AGGREGATE_RUN.log
tail -60 $X/AGGREGATE_RUN.log
cd $X && tar -czf /content/ct_result.tgz *.log *.result.json RESULTS.json runs 2>/dev/null
echo "RESULT_BASE64:$(base64 -w0 /content/ct_result.tgz)"
