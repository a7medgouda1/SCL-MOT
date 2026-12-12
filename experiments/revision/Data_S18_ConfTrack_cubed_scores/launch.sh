#!/bin/bash
# One Colab session on the fastest GPU available (H100 > A100 > G4 > L4), one SSH connection, session stopped on exit.
set -euo pipefail
C=/tmp/acmot-colab-cli.rjlfm3/bin/colab
B="<PROJECTS>"
R="$B/Universal-ACMOT"; D="$R/research/final/revision_tvc_2026_12"; E="$B/acmot_external"
X="$D/extra_conftrack_pow3_colab_20261211_v1"; O="$X/colab"; mkdir -p "$O"
head -1 "$X/PLAN_SHA256.txt" | (cd "$X" && shasum -a 256 -c)
L="$O/filelist.txt"; : > "$L"
add(){ for p in "$@"; do echo "${p#/}" >> "$L"; done; }
cd "$R"; for f in *.py; do add "$R/$f"; done
add "$R/adapters" "$R/tools" "$R/configs" "$R/research/V7_POLICY_LOCK.json" "$D/LOCK_BEFORE.json" "$D/phase1/namespace_wrapper.py"
for n in BY_official_st_V7f_t_pow3 BY_official_st_NATIVE_t_pow3 BY_official_st_V7f BY_official_st_BASELINE; do add "$D/phase1/runs/MOT17-val/$n/trackeval_per_seq.pkl"; done
add "$D/extra_conftrack_pilot_20261202_v1/vendor_release" "$D/extra_conftrack_pilot_20261202_v1/VERIFIED_RELEASE_MANIFEST.json"
add "$D/extra_conftrack_full_match_20261202_v1/cmc_files" "$D/extra_conftrack_full_match_20261202_v1/CMC_SHA256.json" "$D/extra_conftrack_full_match_20261202_v1/AGGREGATE.json"
add "$X/PLAN.json" "$X/PLAN_SHA256.txt" "$X/run_one.py" "$X/aggregate.py" "$X/remote.sh"
add "$E/data_mirror/MOT17/annotations/val_half.json" "$E/data_mirror/MOT17/train" "$E/runs/sparsetrack_A_official/published_detections.pkl" \
    "$E/TOPICTrack/external/weights/mot17_sbs_S50.pth" "$E/BoostTrack/results/gt" "$B/CUE_SELECTION/cue_ablation_tools/TrackEval"
K=$(mktemp -d "${TMPDIR:-/tmp}/acmot-ct-ssh.XXXXXX"); ssh-keygen -q -t ed25519 -N '' -f "$K/key"
GPU=""; N=""; : > "$O/launch.log"
for g in H100 A100 G4 L4; do
  n="acmot-ct-$(echo $g | tr A-Z a-z)-$(date +%s)"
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
python3 -I -c 'import base64,pathlib,sys; p=pathlib.Path(sys.argv[1]); x=[l.split("RESULT_BASE64:",1)[1] for l in p.read_text().splitlines() if l.startswith("RESULT_BASE64:")]; assert len(x)==1, len(x); pathlib.Path(sys.argv[2]).write_bytes(base64.b64decode(x[0],validate=True))' "$O/result_stream.txt" "$O/ct_result.tgz"
mkdir -p "$O/result" && tar -xzf "$O/ct_result.tgz" -C "$O/result"
echo "RESULT_DOWNLOADED $(date -u +%FT%TZ)" | tee -a "$O/launch.log"
