import pathlib,json,csv,os,sys,datetime,hashlib
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase4';keys=['HOTA','DetA','AssA','MOTA','IDF1','FP','FN','IDS']
a=json.loads((p/'ablation_results.json').read_text());rows=[x for x in a['conditions'] if x['status']=='PASS']
with (p/'ablation_full_table.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['host','transform','variant']+[k+suffix for k in keys for suffix in ['','_v7f','_native','_delta','_ci_lo','_ci_hi','_p_le0','_p_ge0']])
 for x in rows:w.writerow([x['host'],x['transform'],x['variant']]+[v for k in keys for v in [x['metrics']['pooled'][k],x['reference'][k],x['native'][k],*[x['paired_variant_minus_v7f'][k][s] for s in ['diff','ci_lo','ci_hi','p_le0','p_ge0']]]])
print('Ablation CSV',len(rows),'rows')
f=p/'holm_family_summary.json'
if f.exists():
 q=json.loads(f.read_text());rj=json.loads((p/'multiplicity_seeds.json').read_text())
 with (p/'holm_full_table.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['family','seed','metric','cell','raw_p','holm_p','significant'])
  for family,v in q.items():
   for seed,z in v['holm'].items():
    for metric,items in z.items():
     for name,x in items.items():w.writerow([family,seed,metric,name,x['raw_p'],x['holm_p'],x['significant']])
 with (p/'seed_intervals_full_table.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['family','cell','status','seed','metric','diff','ci_lo','ci_hi','p_le0','p_ge0'])
  for x in rj['rows']:
   for seed,z in x['seeds'].items():
    for k,v in z.items():w.writerow([x['family'],x['name'],x['status'],seed,k,*[v[s] for s in ['diff','ci_lo','ci_hi','p_le0','p_ge0']]])
 print('Holm and seeds CSV exported')
