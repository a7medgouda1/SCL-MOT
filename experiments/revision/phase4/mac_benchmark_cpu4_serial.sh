#!/bin/zsh
R="<PROJECTS>/Universal-ACMOT"; cd "$R" || exit 1
D="$R/research/final/revision_tvc_2026_12"; E="$(dirname "$R")/acmot_external"; source "$D/phase1/offline_env.sh"
for i in 1 2 3; do
 "$E/venv/bin/python" -B "$D/phase1/namespace_wrapper.py" "$D/phase4/mac_benchmark_cpu4_wrapper.py" "$i" > "$D/phase4/mac_benchmark_cpu4_repeat${i}.log" 2>&1
 if [ $? -ne 0 ]; then echo "STOP cpu4 benchmark repeat $i failed";break;fi
 "$E/venv/bin/python" -B "$D/phase1/namespace_wrapper.py" "$D/phase4/mac_benchmark_cpu4_aggregate.py" || break
done
python3 -B - "$D" <<'PY'
import json,pathlib,sys,hashlib,datetime
d=pathlib.Path(sys.argv[1]);p=d/'phase4';r=pathlib.Path.cwd();l=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];a={n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in l};assert a==l
q={'count':len(l),'all_match':True,'hashes':a,'checked_at':datetime.datetime.now().astimezone().isoformat()};(p/'LOCK_AFTER_CPU4.json').write_text(json.dumps(q,indent=2)+'\n');print('FINAL LOCK',len(l))
f=p/'mac_benchmark_cpu4_aggregate.json'
if f.exists():
 a=json.loads(f.read_text());lines=['','## Mac second-device CPU4 timing',f"Completed repeats: {a['completed_repeats']}/3. Initial five-thread attempt interrupted and excluded, kept separately. CPU4 run uses original benchmark with runtime-only forced CPU and fixed four threads.",'| Arm | Stage | Mean ms | Sample SD ms | P95 ms |','|---|---|---:|---:|---:|']
 for arm,v in a['pooled_arms'].items():
  for k in ('read','det','ctrl','trk','pipe','e2e'):
   x=v[k];lines.append(f"| {arm} | {k} | {x['mean_ms']:.6f} | {x['sd_ms']:.6f} | {x['p95_ms']:.6f} |")
  lines.append(f"Peak observed RSS for {arm}: {v['peak_rss_bytes']} bytes (10 ms sampling; not independent kernel high-water).")
 lines.append('Final lock 12/12 PASS. Detailed data: mac_benchmark_cpu4_aggregate.json.')
 with (p/'PHASE4_REPORT.md').open('a') as f:f.write('\n'.join(lines)+'\n')
PY
