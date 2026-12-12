#!/bin/bash
# Runs on the Colab VM after the bundle is unpacked at / (same absolute paths as the Mac). Detection only.
set -uo pipefail
export HOME=<HOME>
B="<PROJECTS>"
cd "$B/Universal-ACMOT"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=true
R=research/final/revision_tvc_2026_12; X=$R/extra_dancetrack_detswap_20261211_v1; O=/content/dt_out
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
log "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) expected=${ACMOT_EXPECTED_GPU:-?}"
python3 -m pip install -q ultralytics==8.3.200 2>&1 | tail -1
python3 -c "import torch,numpy,cv2,ultralytics;print('versions torch',torch.__version__,'cuda',torch.version.cuda,'numpy',numpy.__version__,'cv2',cv2.__version__,'ultralytics',ultralytics.__version__)"
log "downloading DanceTrack val.zip"
cd /content && curl -sSfL -o val.zip https://huggingface.co/datasets/noahcao/dancetrack/resolve/main/val.zip && unzip -q val.zip -d /content/dt && rm -f val.zip && log "unzipped" || { log "DOWNLOAD FAILED"; exit 3; }
V=$(dirname "$(find /content/dt -maxdepth 3 -type d -name 'dancetrack0004' | head -1)"); log "images root $V ($(ls "$V" | wc -l) dirs)"
cd "$B/Universal-ACMOT"
mkdir -p "$O"
python3 $X/detect_dance.py "$V" yolov8n "$O" > "$O/detect_yolov8n.log" 2>&1 &
P1=$!
python3 $X/detect_dance.py "$V" rtdetr_l "$O" > "$O/detect_rtdetr_l.log" 2>&1 &
P2=$!
wait $P1; echo "exit $?" >> "$O/detect_yolov8n.log"; wait $P2; echo "exit $?" >> "$O/detect_rtdetr_l.log"
log "yolov8n: $(tail -2 "$O/detect_yolov8n.log" | tr '\n' ' ')"
log "rtdetr_l: $(tail -2 "$O/detect_rtdetr_l.log" | tr '\n' ' ')"
cd "$O" && tar -czf /content/dt_result.tgz *.log *.json *.pickle 2>/dev/null
ls -la /content/dt_result.tgz
echo "RESULT_BASE64:$(base64 -w0 /content/dt_result.tgz)"
