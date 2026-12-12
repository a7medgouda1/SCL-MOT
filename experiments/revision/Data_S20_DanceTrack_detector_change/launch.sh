#!/bin/bash
# One Colab session on the fastest GPU available (H100 > A100 > G4 > L4), one SSH connection, session stopped on exit.
set -euo pipefail
C=/tmp/acmot-colab-cli.rjlfm3/bin/colab
B="<PROJECTS>"
R="$B/Universal-ACMOT"; D="$R/research/final/revision_tvc_2026_12"; E="$B/acmot_external"
X="$D/extra_dancetrack_detswap_20261211_v1"; O="$X/colab"; mkdir -p "$O"
head -1 "$X/PLAN_SHA256.txt" | (cd "$X" && shasum -a 256 -c)
L="$O/filelist.txt"; : > "$L"
add(){ for p in "$@"; do echo "${p#/}" >> "$L"; done; }
cd "$R"; for f in *.py; do add "$R/$f"; done
add "$R/adapters" "$R/tools" "$R/configs" "$R/rtdetr-l.pt" "$B/CUE_SELECTION/yolov8n.pt"
add "$X/PLAN.json" "$X/PLAN_SHA256.txt" "$X/detect_dance.py" "$X/remote.sh"
K=$(mktemp -d "${TMPDIR:-/tmp}/acmot-dt-ssh.XXXXXX"); ssh-keygen -q -t ed25519 -N '' -f "$K/key"
GPU=""; N=""; : > "$O/launch.log"
for g in H100 A100 G4 L4; do
  n="acmot-dt-$(echo $g | tr A-Z a-z)-$(date +%s)"
  echo "REQUEST_GPU $g $n" | tee -a "$O/launch.log"
  "$C" new -s "$n" --gpu "$g" </dev/null > "$O/new_$g.log" 2>&1 || true
  cat "$O/new_$g.log" >> "$O/launch.log"
  if grep -q "Session READY" "$O/new_$g.log"; then GPU=$g; N=$n; break; fi
  "$C" stop -s "$n" </dev/null >/dev/null 2>&1 || true
done
[ -n "$N" ] || { echo NO_GPU_ALLOCATED | tee -a "$O/launch.log"; exit 4; }
echo "ALLOCATED $GPU $N $(date -u +%FT%TZ)" | tee -a "$O/launch.log"
trap '"$C" stop -s "$N" </dev/null 2>&1 | tee -a "$O/launch.log" || true' EXIT
COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='.git' -cf - -C / -T "$L" \
 | "$C" ssh -i "$K/key" -s "$N" -- "set -eu; cd /; tar -xf -; ACMOT_EXPECTED_GPU=$GPU bash '${X#/}/remote.sh'" \
   > "$O/result_stream.txt" 2> "$O/remote_stderr.log" || echo "REMOTE_EXIT $?" | tee -a "$O/launch.log"
python3 -I -c 'import base64,pathlib,sys; p=pathlib.Path(sys.argv[1]); x=[l.split("RESULT_BASE64:",1)[1] for l in p.read_text().splitlines() if l.startswith("RESULT_BASE64:")]; assert len(x)==1, len(x); pathlib.Path(sys.argv[2]).write_bytes(base64.b64decode(x[0],validate=True))' "$O/result_stream.txt" "$O/dt_result.tgz"
mkdir -p "$O/result" && tar -xzf "$O/dt_result.tgz" -C "$O/result"
echo "RESULT_DOWNLOADED $(date -u +%FT%TZ)" | tee -a "$O/launch.log"
