"""Paths and checks for the matched, label-free preparation."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
E=D.parent
R=E.parent
sys.path.insert(0,str(E))
from prepare import ROOT,S7,PIN,pinned,digest,require as check,read
import evaluation as ev
XS=ROOT/'adarpro/short_context/cross_species'
OLD=R.parent/'species_transfer'
BANK=R/'picture_addin/species/ready/pictures_puzzler_eterna.npy'
ADE=ROOT/'adarpro/data/AdarEdit_5c8b57d/results'
FULL=dict(Octopus=1678,Ptychodera=1634,Strongylocentrotus=1493)
MATCH={**FULL,'Octopus':1677}
KEY=['species','split','line_no']
ID=KEY+['region_id','molecule_key','local_position','site_index','example_id']
def store(path,z):
    with path.open('x') as f:
        json.dump(z,f,indent=2,allow_nan=False,default=lambda x:x.item())
        f.write('\n')
def parquet(path,x):
    with path.open('xb') as f: x.to_parquet(f,index=False)
def relative(path):return str(path.relative_to(ROOT))
def hashes(paths):return {relative(f):digest(f) for f in paths}
def verify(pins):
    for name,h in pins.items():pinned(ROOT/name,h)
def counts(x,expected):
    check(x.groupby('species').size().to_dict()==expected and x.split.eq('test').all(),'counts')
    check(not x.duplicated(KEY).any() and not x[KEY].isna().any().any(),'keys')
def same(a,b,cols):
    check(len(a)==len(b),'length')
    for c in cols:check(np.array_equal(a[c],b[c]),c)
def gapcheck(x):
    b=x.gap_bp.to_numpy()
    check(np.isfinite(b).all() and (b>=1).all() and (b==np.floor(b)).all(),'inclusive gap')
    np.testing.assert_array_equal(x.gap,x.gap_log1p)
    np.testing.assert_allclose(x.gap,np.log(b),rtol=0,atol=1e-12)
    np.testing.assert_array_equal(x.gap,np.log1p(b-1))
