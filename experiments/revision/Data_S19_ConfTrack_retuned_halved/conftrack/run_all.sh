#!/bin/zsh
# ConfTrack on halved scores, oracle-retuned thresholds (PLAN.json). Usage: run_all.sh smoke|full
B="<PROJECTS>"
cd "$B/Universal-ACMOT" || exit 1
export ACMOT_ROOT="$PWD" ACMOT_EXT="$B/acmot_external"
export ACMOT_TRACKEVAL="$B/CUE_SELECTION/cue_ablation_tools/TrackEval"
export ACMOT_MOT17_GT="$ACMOT_EXT/BoostTrack/results/gt"
export PYTHONPATH="$PWD:$ACMOT_TRACKEVAL"
PY="$ACMOT_EXT/venv/bin/python"
R=research/final/revision_tvc_2026_12
H=$R/extra_conftrack_halved_retuned_20261211_v1/conftrack
if [ "$1" = smoke ]; then
  "$PY" $R/phase1/namespace_wrapper.py $H/run_one.py --smoke mps MOT17-05-FRCNN > $H/SMOKE_MPS_05c.log 2>&1
  echo "exit $?" >> $H/SMOKE_MPS_05c.log
  exit 0
fi
for s in MOT17-02-FRCNN MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN; do
  [ -f $H/$s.result.json ] && continue
  "$PY" $R/phase1/namespace_wrapper.py $H/run_one.py --run mps $s > $H/$s.log 2>&1
  echo "exit $?" >> $H/$s.log
done
echo ALL_DONE > $H/ALL_DONE.txt
