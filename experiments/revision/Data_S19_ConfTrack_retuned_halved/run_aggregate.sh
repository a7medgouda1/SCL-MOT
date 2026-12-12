#!/bin/zsh
B="<PROJECTS>"
cd "$B/Universal-ACMOT" || exit 1
export ACMOT_ROOT="$PWD" ACMOT_EXT="$B/acmot_external"
export ACMOT_TRACKEVAL="$B/CUE_SELECTION/cue_ablation_tools/TrackEval"
export ACMOT_MOT17_GT="$ACMOT_EXT/BoostTrack/results/gt"
export PYTHONPATH="$PWD:$ACMOT_TRACKEVAL"
PY="$ACMOT_EXT/venv/bin/python"
R=research/final/revision_tvc_2026_12
X=$R/extra_conftrack_halved_retuned_20261211_v1
"$PY" $R/phase1/namespace_wrapper.py $X/aggregate.py > $X/AGGREGATE_RUN.log 2>&1
echo "exit $?" >> $X/AGGREGATE_RUN.log
