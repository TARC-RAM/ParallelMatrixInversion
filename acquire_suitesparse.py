"""Discover, download, screen, convert, and native-verify SuiteSparse matrices.

Uses the official ssstats.csv and documented Matrix Market archive endpoint.
No source values are changed. Failed candidates are logged and scanning continues.
"""
import argparse, csv, hashlib, io, json, math, re, struct, tarfile, time
from pathlib import Path
import requests
import numpy as np
from scipy.io import mmread
from scipy.sparse import issparse
from scipy.sparse.linalg import LinearOperator, onenormest, splu

INDEX = 'https://sparse.tamu.edu/files/ssstats.csv'
SITE = 'https://sparse.tamu.edu'
ARCHIVE = 'https://suitesparse-collection-website.herokuapp.com/MM/{group}/{name}.tar.gz'
MAGIC=b'PMINV001'; HEADER=struct.Struct('<8sII')


def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()


def read_index(session):
 r=session.get(INDEX,timeout=60); r.raise_for_status(); rows=r.text.splitlines()
 # Official CSV has two metadata lines, then Group,Name,nrows,ncols,nnz,nzero,
 # pattern_symmetry,numerical_symmetry,isBinary,isReal,posdef,...
 return list(csv.reader(rows[2:])), hashlib.sha256(r.content).hexdigest()


def download_matrix(session, group, name, target):
 url=ARCHIVE.format(group=group,name=name)
 target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists(): archive_bytes=target.read_bytes()
 else:
  r=session.get(url,timeout=(20,180)); r.raise_for_status(); archive_bytes=r.content; target.write_bytes(archive_bytes)
 with tarfile.open(fileobj=io.BytesIO(archive_bytes),mode='r:gz') as tf:
  members=[m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith('.mtx')]
  # Collection archives can contain multiple related matrices; choose the exact
  # requested matrix basename, not an arbitrary first entry.
  exact=[m for m in members if Path(m.name).stem.lower()==name.lower()]
  if len(exact)==1: members=exact
  elif len(members)!=1: raise ValueError(f'Cannot uniquely identify {name}.mtx among {len(members)} Matrix Market files')
  src=tf.extractfile(members[0]); matrixbytes=src.read()
 return url, members[0].name, matrixbytes


def size_band(n):
 for lo,hi in ((8,64),(65,128),(129,256),(257,512),(513,1024),(1025,2048),(2049,4096)):
  if lo<=n<=hi:return f'{lo}-{hi}'
 return 'outside'


def run(args):
 out=args.output.resolve(); original=out/'originals'; converted=out/'converted'; original.mkdir(parents=True,exist_ok=True); converted.mkdir(parents=True,exist_ok=True)
 session=requests.Session(); session.headers['User-Agent']='ParallelMatrixInversion public dataset research/1.0'
 rows,index_hash=read_index(session)
 # Square, real and hardware-compatible candidates only; symmetry/definiteness
 # are not requirements for Gauss-Jordan inversion.
 candidates=[]
 for row in rows:
  try:
   g,name=row[0],row[1]; nr,nc,nnz=int(row[2]),int(row[3]),int(row[4]); real=int(row[9])
  except (IndexError,ValueError): continue
  if nr==nc and 8<=nr<=args.max_dimension and real==1 and nnz>0:
   candidates.append((g,name,nr,nnz,row))
 # Sweep all size bands in round-robin, largest first within category; the index is exhaustive.
 bands={b:[] for b in ('8-64','65-128','129-256','257-512','513-1024','1025-2048','2049-4096')}
 for c in candidates:
  b=size_band(c[2])
  if b in bands: bands[b].append(c)
 for b in bands: bands[b].sort(key=lambda x:(-x[2],x[0],x[1]))
 ordered=[]
 while any(bands.values()):
  for b in bands:
   if bands[b]: ordered.append(bands[b].pop(0))
 accepted=[]; rejects=[]; seen=set(); prior={}
 if (out/'acquisition_state.json').exists():
  prior=json.loads((out/'acquisition_state.json').read_text(encoding='utf8'))
  accepted=prior.get('accepted',[]); rejects=prior.get('rejected',[])
  retry_markers=('positive definite','not symmetric','numerically symmetric','Expected one Matrix Market file','Cannot uniquely identify')
  retry={x['dataset_id'] for x in rejects if any(s in x.get('rejection_reason','').lower() for s in retry_markers)}
  seen={x['dataset_id'] for x in accepted+rejects if x['dataset_id'] not in retry}
  rejects=[x for x in rejects if x['dataset_id'] in seen]
 for idx,(group,name,n,nnz,meta) in enumerate(ordered,1):
  did=re.sub(r'[^A-Za-z0-9_.-]+','-',f'{group}-{name}')
  if did in seen: continue
  print(f'[{idx}/{len(ordered)}] {did} n={n}',flush=True)
  rec={'dataset_id':did,'name':name,'group':group,'source':'SuiteSparse Matrix Collection','source_url':f'{SITE}/{group}/{name}', 'download_url':ARCHIVE.format(group=group,name=name),'license':'See individual SuiteSparse collection entry; verify attribution/licence before redistribution','index_sha256':index_hash,'index_metadata':meta,'dimension':n,'nnz_index':nnz,'size_band':size_band(n)}
  try:
   archive=original/f'{did}.tar.gz'
   url,member,raw=download_matrix(session,group,name,archive)
   mtx=original/f'{did}.mtx'; mtx.write_bytes(raw)
   mat=mmread(io.BytesIO(raw))
   if mat.shape!=(n,n): raise ValueError(f'index/file shape mismatch: {mat.shape}')
   if np.iscomplexobj(mat.data if issparse(mat) else mat): raise ValueError('complex-valued payload')
   if not np.isfinite(mat.data if issparse(mat) else mat).all(): raise ValueError('nonfinite values')
   # Matrix Market symmetry and duplicate-coordinate semantics are handled by SciPy.
   A=mat.tocsr().astype(np.float64) if issparse(mat) else np.asarray(mat,dtype=np.float64)
   if issparse(A): A.sum_duplicates(); A.eliminate_zeros()
   # General-matrix invertibility and 1-norm condition estimate. Sparse LU
   # detects numerical singularity; onenormest avoids dense eigenvalue/SVD work.
   if issparse(A):
    lu=splu(A.tocsc())
    norm_a=float(__import__('scipy').sparse.linalg.norm(A,ord=1))
    invop=LinearOperator(A.shape,matvec=lu.solve,rmatvec=lambda v:lu.solve(v,'T'),matmat=lu.solve)
    cond=norm_a*float(onenormest(invop))
   else:
    if n*n*8>args.max_dense_bytes: raise ValueError('dense matrix exceeds configured hardware memory limit')
    cond=float(np.linalg.cond(A,1))
   if not math.isfinite(cond) or cond>args.max_condition: raise ValueError(f'condition estimate 1-norm {cond:g} exceeds {args.max_condition:g}')
   if not math.isfinite(cond) or cond>args.max_condition: raise ValueError(f'condition estimate {cond:g} exceeds {args.max_condition:g}')
   dense=A.toarray() if issparse(A) else np.asarray(A)
   if dense.nbytes>args.max_dense_bytes: raise ValueError(f'dense input would require {dense.nbytes} bytes, above configured limit')
   dense=np.asarray(dense,dtype='<f8',order='C'); outbin=converted/f'{did}.bin'
   with outbin.open('wb') as f: f.write(HEADER.pack(MAGIC,n,0)); dense.tofile(f)
   if any(r.get('converted_sha256')==sha(outbin) for r in accepted): raise ValueError('duplicate matrix payload; not a distinct dataset')
   rec.update(original_file=str(mtx.resolve()),archive_file=str(archive.resolve()),original_file_size=mtx.stat().st_size,archive_size=archive.stat().st_size,original_sha256=sha(mtx),archive_sha256=sha(archive),download_url=url,member=member,nnz=int(np.count_nonzero(dense)),density=float(np.count_nonzero(dense)/(n*n)),classification='real square matrix (symmetry/definiteness not required)',condition_estimate_1norm=cond,converted_file=str(outbin.resolve()),converted_size=outbin.stat().st_size,converted_sha256=sha(outbin))
   # Native sequential is the acceptance gate; nonzero exit or malformed output is a rejection.
   import subprocess
   cp=subprocess.run([str(args.sequential.resolve()),'--dataset',str(outbin.resolve())],capture_output=True,text=True,timeout=args.native_timeout)
   rec['native_output']=(cp.stdout+'\n'+cp.stderr)[-4000:]
   m=re.search(r'^PMI_RESULT .*? ([0-9.eE+-]+) ([-+0-9.eE]+) (passed|failed) (\w+)',cp.stdout,re.M)
   if cp.returncode!=0 or not m or m.group(3)!='passed': raise ValueError(f'Sequential native verification failed (exit {cp.returncode}): {rec["native_output"]}')
   rec.update(validation_status='accepted',native_verification_error=float(m.group(2)),native_verification_method=m.group(4))
   accepted.append(rec)
  except Exception as e:
   rec.update(validation_status='rejected',rejection_reason=f'{type(e).__name__}: {e}')
   rejects.append(rec)
  seen.add(did)
  print(f'Progress: accepted {len(accepted)}; rejected {len(rejects)}; remaining target {max(0,args.target-len(accepted))}',flush=True)
  state={'index_url':INDEX,'index_sha256':index_hash,'candidates_in_index':len(candidates),'eligible_candidates':len(ordered),'accepted':accepted,'rejected':rejects}
  (out/'acquisition_state.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf8')
  if len(accepted)>=args.target: break
 # runner compatible manifest only for accepted datasets
 entries=[{'dataset_id':r['dataset_id'],'dimension':r['dimension'],'seed':0,'path':str(Path(r['converted_file']).relative_to(out)).replace('\\','/'),'size_bytes':r['converted_size'],'sha256':r['converted_sha256']} for r in accepted]
 (out/'benchmark_manifest.json').write_text(json.dumps({'format':'PMINV001','smoke':False,'datasets':entries},indent=2)+'\n',encoding='utf8')
 (out/'dataset_manifest.json').write_text(json.dumps(accepted,indent=2)+'\n',encoding='utf8')
 keys=list(dict.fromkeys(k for r in accepted for k in r))
 with (out/'dataset_manifest.csv').open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows([{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in accepted])
 with (out/'rejections.csv').open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=['dataset_id','group','name','dimension','size_band','source_url','download_url','rejection_reason']);w.writeheader();w.writerows([{k:r.get(k,'') for k in w.fieldnames} for r in rejects])
 print(f"Discovery complete: {len(accepted)} accepted, {len(rejects)} rejected, {len(candidates)} eligible index candidates")

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/public-suitesparse'));p.add_argument('--sequential',type=Path,default=Path('build/x64/Release/Sequential.exe'));p.add_argument('--target',type=int,default=100);p.add_argument('--max-dimension',type=int,default=4096);p.add_argument('--max-condition',type=float,default=1e8);p.add_argument('--max-dense-bytes',type=int,default=2_000_000_000);p.add_argument('--native-timeout',type=int,default=1800);run(p.parse_args())
