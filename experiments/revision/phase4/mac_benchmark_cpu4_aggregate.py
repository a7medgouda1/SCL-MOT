import os,pathlib,json,numpy as np
r=pathlib.Path(os.environ['ACMOT_ROOT']);p=r/'research/final/revision_tvc_2026_12/phase4';rows=[]
for i in [1,2,3]:
 f=p/f'mac_benchmark_cpu4_repeat{i}.json'
 if not f.exists():continue
 raw=json.loads((p/f'mac_benchmark_cpu4_repeat{i}_raw.json').read_text());q=json.loads(f.read_text());rows.append((q,raw))
o={'completed_repeats':len(rows),'protocol':'Second CPU device; original benchmark arguments, 4 torch intra-op threads, warmup 10 per sequence, 2279 timed frames per arm per repeat; fresh process each repeat, baseline then SCL; page cache warmed; SD sample standard deviation. RSS max observed per arm at 10ms sampling.','hardware':rows[0][1]['hardware'] if rows else None,'repeats':[x[0] for x in rows],'pooled_arms':{}}
for arm in ['baseline','v7']:
 if not rows:break
 rec=[y for _,a in rows for y in a['records'][arm]];x={}
 for k in ['read','det','ctrl','trk','pipe','e2e']:
  v=1000*np.array([q[k] for q in rec]);x[k]={'mean_ms':float(v.mean()),'sd_ms':float(v.std(ddof=1)),'p95_ms':float(np.percentile(v,95))}
 x['peak_rss_bytes']=max(q['peak_rss_bytes'][arm] for q,_ in rows);x['frames']=len(rec);o['pooled_arms'][arm]=x
(p/'mac_benchmark_cpu4_aggregate.json').write_text(json.dumps(o,indent=2)+'\n')
print('BENCHMARK AGGREGATE',len(rows),'of 3',flush=True)
