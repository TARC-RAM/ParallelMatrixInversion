"""Fetch the CC-BY-4.0 SuiteSparse source archive bundle from this GitHub repo,
extract original Matrix Market files, convert to PMINV001 and native-screen them.
"""
import argparse, csv, hashlib, io, json, re, shutil, struct, subprocess, tarfile, tempfile
from pathlib import Path
import requests
from prepare_public_datasets import convert

OWNER='TARC-RAM'; REPO='ParallelMatrixInversion'; BRANCH='main'
BUNDLE_BASE=f'https://raw.githubusercontent.com/{OWNER}/{REPO}/{BRANCH}/data/bundle-parts'
BUNDLE_PARTS=20
BUNDLE_PART_SIZE=220000
CATALOG=f'https://raw.githubusercontent.com/{OWNER}/{REPO}/{BRANCH}/data/dataset_manifest.csv'
BUNDLE_SHA256='65e7970099b0898a83c0a17de7c4629b036f04b1cb9d08e2dbc578f2e67054e7'


def fetch(url, path):
 r=requests.get(url,timeout=(30,300));r.raise_for_status();path.write_bytes(r.content);return r.content

def safe_members(tf):
 for m in tf.getmembers():
  if m.name.startswith('/') or '..' in Path(m.name).parts: raise ValueError(f'Unsafe archive member {m.name!r}')
  if m.isfile(): yield m

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--sequential',type=Path,default=None);p.add_argument('--max-dimension',type=int,default=4096);p.add_argument('--limit',type=int,default=None,help='Optional small transfer/conversion validation subset');a=p.parse_args()
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=True); bundle=out/'suitesparse-originals.tar.gz';catalogfile=out/'dataset_manifest.csv'
 parts=[]
 for i in range(BUNDLE_PARTS):
  partpath=out/f'bundle-part-{i:02d}.bin'
  parts.append(fetch(f'{BUNDLE_BASE}/part-{i:02d}.bin',partpath))
 raw=b''.join(parts);bundle.write_bytes(raw);got=hashlib.sha256(raw).hexdigest()
 if got!=BUNDLE_SHA256: raise SystemExit(f'Bundle checksum mismatch: expected {BUNDLE_SHA256}, got {got}')
 fetch(CATALOG,catalogfile)
 originals=out/'originals'; originals.mkdir(exist_ok=True)
 with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as outer:
  for m in safe_members(outer):
   if not m.name.lower().endswith('.tar.gz'): continue
   dest=originals/Path(m.name).name
   if not dest.exists(): dest.write_bytes(outer.extractfile(m).read())
 rows=[]
 with catalogfile.open(newline='',encoding='utf-8') as f:
  for metadata in csv.DictReader(f):
   archive=originals/f"{metadata['dataset_id']}.tar.gz"
   with tarfile.open(archive,'r:gz') as inner:
    files=[m for m in safe_members(inner) if m.name.lower().endswith('.mtx')]
    exact=[m for m in files if Path(m.name).stem.lower()==metadata['name'].lower()]
    if len(exact)==1: files=exact
    elif len(files)!=1: raise ValueError(f"Unable to identify original Matrix Market file for {metadata['dataset_id']}")
    mtxpath=originals/f"{metadata['dataset_id']}.mtx";mtxpath.write_bytes(inner.extractfile(files[0]).read())
   rows.append({'dataset_id':metadata['dataset_id'],'name':metadata['name'],'source':'SuiteSparse Matrix Collection','webpage':metadata['source_url'],'download_url':metadata['download_url'],'license':metadata['license'],'path':str(mtxpath)})
 if a.limit is not None: rows=rows[:max(0,a.limit)]
 records,rejected=convert(rows,out,a.max_dimension)
 # Native Sequential verification is optional for preparation-only use, but when
 # supplied it is a strict gate. The native tolerance is never changed here.
 if a.sequential:
  valid=[]
  for r in records:
   if r['validation_status']!='screened_candidate': continue
   cp=subprocess.run([str(a.sequential.resolve()),'--dataset',r['converted_path']],capture_output=True,text=True,timeout=1800)
   m=re.search(r'^PMI_RESULT .*? ([0-9.eE+-]+) ([-+0-9.eE]+) (passed|failed) (\w+)',cp.stdout,re.M)
   if cp.returncode==0 and m and m.group(3)=='passed':
    r['validation_status']='native_verified';r['native_verification_error']=float(m.group(2));r['native_verification_method']=m.group(4);valid.append(r)
   else: rejected.append({'dataset_id':r['dataset_id'],'reason':f'native verification rejected (exit {cp.returncode}): {(cp.stdout+cp.stderr)[-1000:]}'})
  records=valid
  (out/'dataset_manifest.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
  with (out/'rejections.csv').open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=['dataset_id','reason','dimension','condition_estimate_2norm']);w.writeheader();w.writerows(rejected)
  entries=[]
  for r in records:
   entries.append({'dataset_id':r['dataset_id'],'dimension':r['dimension'],'seed':0,'path':Path(r['converted_path']).relative_to(out).as_posix(),'size_bytes':r['converted_size_bytes'],'sha256':r['converted_sha256']})
  (out/'benchmark_manifest.json').write_text(json.dumps({'format':'PMINV001','smoke':False,'datasets':entries},indent=2)+'\n',encoding='utf-8')
 print(f'Downloaded/extracted {len(rows)} originals; converted {len(records)} retained datasets; output {out}')
if __name__=='__main__':main()
