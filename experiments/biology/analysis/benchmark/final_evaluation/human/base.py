from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
E=D.parent
R=E.parent
ROOT=R.parents[1]
C=ROOT/'upstream'
SC=ROOT/'adarpro/short_context'
B=R/'training_batch'
T={'Artery':(4792,151),'Brain':(4566,148),'Liver':(4150,130),'MuscleSkeletal':(1425,140),'Combined':(4864,179)}
def check(ok,why):
    if not ok: raise ValueError(why)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def pin(p,h):
    check(sha(p)==h,p)
    return p
def read(p):return json.loads(p.read_text())
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False,default=lambda a:a.item())
def save(name,x):
    f=D/name
    check(not f.exists() and 'label' not in x.columns,name)
    x.to_parquet(f,index=False)
    return sha(f)
design='beb21403dcc2429a796625ae7ac9feabc6065ffcd016982bbbfad508d1bcfd0d'
inv=read(pin(E/'checked/candidate.json',design))
manifest=C/'provenance/release_manifest.sha256'
published={s.split(maxsplit=1)[1]:s.split()[0] for s in manifest.read_text().splitlines() if s.strip()}
BED='data/derived/genomic_mapping/bed_pair_gaps.parquet'
MASTER='data/derived/site_master.parquet'
MET='results/adarpro/final_locked_test/metrics.csv'
def permitted(path):
    check(path in [BED,MASTER,MET],path)
    return pin(C/path,published[path])
