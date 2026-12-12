#!/bin/bash
# Runs on the Colab VM after the bundle is unpacked at / (same absolute paths as the Mac).
set -uo pipefail
export HOME=<HOME>
R="<REPO>"
D="$R/research/final/revision_tvc_2026_12"; E="$(dirname "$R")/acmot_external"
X="$D/extra_noisy_W_rescue_colab_20261211_v1"; K="$HOME/acmot_work/kitti"
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
log "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) expected=${ACMOT_EXPECTED_GPU:-?}"
log "CPU: $(nproc) cores; $(python3 -V)"
python3 -m pip install -q cython 2>&1 | tail -1
python3 -m pip install -q numpy==2.2.6 scipy==1.18.1 opencv-python==4.11.0.86 lap==0.5.13 filterpy==1.4.5 cython_bbox==0.1.5 ultralytics==8.3.200 2>&1 | tail -2
python3 -c "import numpy,scipy,cv2,lap,filterpy,ultralytics;print('versions',numpy.__version__,scipy.__version__,cv2.__version__,ultralytics.__version__)"
mkdir -p "$E/venv/bin"; ln -sf "$(command -v python3)" "$E/venv/bin/python"
# KITTI frames (BoT-SORT only): official archive, checked against the Mac manifest
log "downloading KITTI tracking images"
cd /content && curl -sSfL -o kitti_img.zip https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_image_2.zip && \
 unzip -q kitti_img.zip 'training/image_02/*' -d /content/kitti_img && log "unzipped" || log "IMAGE DOWNLOAD FAILED"
mkdir -p "$K/png" "$K/view/sequences"
for s in $(seq -f %04g 0 20); do
  [ -d /content/kitti_img/training/image_02/$s ] && mv /content/kitti_img/training/image_02/$s "$K/png/$s"
  mkdir -p "$K/view/sequences/$s"
  for f in "$K/png/$s"/*.png; do [ -e "$f" ] || continue; b=$(basename "$f" .png); ln -sf "$f" "$K/view/sequences/$s/$b.jpg"; done
done
rm -f /content/kitti_img.zip
if (cd "$K/png" && sha256sum -c --quiet "$X/IMAGES_SHA256.txt"); then touch "$X/IMAGES_OK"; log "image manifest OK"; else log "IMAGE MANIFEST MISMATCH: BoT-SORT cells will be skipped"; fi
source "$D/phase1/offline_env.sh"
mkdir -p "$YOLO_CONFIG_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$TORCH_HOME" "$HF_HOME"
export YOLO_OFFLINE=true
log "start run"
cd "$R" && "$E/venv/bin/python" -B "$D/phase1/namespace_wrapper.py" "$X/run_w_rescue.py" > "$X/RUN.log" 2>&1
echo "exit $?" >> "$X/RUN.log"; log "run finished: $(tail -1 "$X/RUN.log")"
tail -40 "$X/RUN.log"
cd "$X" && tar -czf /content/wr_result.tgz RUN.log RESULTS.json RESULTS.partial.json IMAGES_OK outputs 2>/dev/null
ls -la /content/wr_result.tgz
echo "RESULT_BASE64:$(base64 -w0 /content/wr_result.tgz)"
