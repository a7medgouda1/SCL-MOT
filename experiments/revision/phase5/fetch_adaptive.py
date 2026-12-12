import json,pathlib,hashlib,os,requests
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase5';tree=json.loads((d/'A7/Adaptive_tree.json').read_text());pin='d8d4c7330e54138f7d6df58aefe194bef6d2c960';assert tree['sha']==pin
wanted=['trackers/bytetrack/'+x for x in ['byte_tracker.py','basetrack.py','kalman_filter.py','matching.py','cmc.py']]+['track.py']
items={x['path']:x for x in tree['tree']};records=[];n=0
for name in wanted:
 x=items.get(name)
 if not x:continue
 dest=p/'adaptive_source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
 if name.endswith('/byte_tracker.py'):b=(d/'A7/Adaptive_byte_tracker.py').read_bytes();src='previously fetched pinned source'
 elif dest.exists():b=dest.read_bytes();src='existing verified source'
 else:
  assert x['size']<100000
  url=f'https://raw.githubusercontent.com/linh-gist/AdaptConfByteTrack/{pin}/{name}'
  with requests.get(url,stream=True,timeout=(15,30)) as response:
   response.raise_for_status();b=bytearray()
   for c in response.iter_content(8192):
    n+=len(c);assert n<=500000;b.extend(c);assert len(b)<=x['size']
   b=bytes(b)
  src=url
 assert len(b)==x['size'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x['sha'],name
 if not dest.exists():dest.write_bytes(b)
 records.append({'path':name,'bytes':len(b),'git_blob':x['sha'],'source':src,'sha256':hashlib.sha256(b).hexdigest()})
 (p/'adaptive_fetch.json').write_text(json.dumps({'commit':pin,'transferred_body_bytes':n,'files':records},indent=2)+'\n')
 print(name,len(b),src,flush=True)
print('FETCH PASS',n,flush=True)
