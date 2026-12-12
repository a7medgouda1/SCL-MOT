#!/bin/zsh
R="<PROJECTS>/Universal-ACMOT"; cd "$R" || exit 1
D="$R/research/final/revision_tvc_2026_12"; E="$(dirname "$R")/acmot_external"; source "$D/phase1/offline_env.sh"
export YOLO_OFFLINE=true
X="$D/extra_noisy_mode_sensitivity_20261210_v1"
"$E/venv/bin/python" -B "$D/phase1/namespace_wrapper.py" "$X/run_noisy_sensitivity.py" > "$X/RUN.log" 2>&1
echo "exit $?" >> "$X/RUN.log"
touch "$X/RUN_FINISHED.txt"
