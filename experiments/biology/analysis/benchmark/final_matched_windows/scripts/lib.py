"""Shared train/validation paths, integrity checks and atomic receipts."""
from pathlib import Path
import hashlib, json, csv, sys, os
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
B=Path(__file__).resolve().parents[1]
R=B.parent
ROOT=R.parents[1]
A=ROOT/'upstream'
SC=ROOT/'adarpro/short_context'
PIC=SC/'ideas/I8_fold_accessibility/C_picture_cnn'
I=R/'picture_addin'
J=I/'combined/inputs'
S=R/'second_stage'
T=['Artery','Brain','Liver','MuscleSkeletal','Combined']
ID=['example_id','context','pair_id','pair_local_key','label','development_fold','source_split']
IN=R/'training_batch/inputs'
LOG=B/'logs'
def check(ok,why):
    if not ok: raise RuntimeError(str(why))
def sha(f):
    d=hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(1048576),b''): d.update(b)
    return d.hexdigest()
def read(f):return json.loads(f.read_text())
def save(f,d):
    tmp=f.with_suffix('.partial')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n')
    tmp.replace(f)
def frame(f,df):
    tmp=f.with_suffix('.partial')
    df.to_parquet(tmp,index=False)
    tmp.replace(f)
def match(a,b,cols):
    for c in cols:
        check(a[c].reset_index(drop=True).eq(b[c].reset_index(drop=True)).all(),c)
def pin(f,expected=None):
    digest=sha(f)
    if expected is not None: check(digest==expected,f)
    return digest
lock=R/'checks/s7_freeze.json'
pin(lock,'3e5d8b5067afcda1bfb37ff0b89701833aeba85510ee99348ece1ea0d36e4169')
spec=read(lock)
jobs=R/'checks/s7_batch_proposal.csv'
pin(jobs,'533a2ac60ff3affe5280d3b060db4c0f5e7b10bb5a36fee23dec38730313502a')
with jobs.open() as stream: previous=list(csv.DictReader(stream))
arms=['short_local','short_graph','long_picture_no_gap','short_picture_no_gap']
tasks=[]
for arm in arms:
    for tissue in ['MuscleSkeletal','Brain','Artery','Combined','Liver']:
        z=spec['endpoints'][tissue]
        rows=[r for r in previous if r['tissue']==tissue and r['arm']==arm and r['outer']=='0']
        check([int(r['seed']) for r in rows]==spec['picture_seeds' if 'picture' in arm else 'graph_local_seeds'],arm)
        for r in rows:
            tasks.append(dict(r,slot=str(len(tasks)),outer='published',select='valid',draws_per_epoch=str(z['train']),
                              selection_rows=str(z['valid']),status='released'))
check(len(tasks)==100 and sum(int(r['minutes']) for r in tasks)==16500,'limit')

def frozen(f):return pin(f,spec['sha256'][str(f.relative_to(ROOT))])
def canonical(t):
    path=A/'data/derived/site_master.parquet'
    frozen(path)
    x=pd.read_parquet(path,filters=[('context','=',t)]).reset_index(drop=True)
    check(set(x.source_split)=={'train','valid'} and x.example_id.is_unique,t)
    return x
