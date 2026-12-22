"""Development comparisons with explicitly named inputs."""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
HERE = Path(__file__).resolve().parent
PIC = HERE.parent / 'picture_addin'
sys.path.insert(0, str(PIC))
import check_reuse as cr
from check_reuse import PNAS, SHORT, CONTEXTS, PNAS_SEEDS, FOLDS, sha256
from concurrent.futures import ProcessPoolExecutor
import os
OUT = HERE / os.environ.get('S6_OUT','run')
OUT.mkdir(exist_ok=True)
S14 = SHORT/'s14_mistakes'
S15 = SHORT/'s15_addin'
S16 = SHORT/'s16_retrain'
MASTER = PNAS/'data/derived/site_master.parquet'
SIZE = dict(zip(CONTEXTS, [(19170,607),(19391,612),(15509,508),(5967,585),(19098,705)]))
DUP = ['intrinsic__sequence_length','geometry__arm_length_abs_difference','intrinsic__whole_gc',
       'intrinsic__paired_fraction','intrinsic__stem_opening_run_count']
GAP = 'inv_genomic_gap_log1p'
CONSTANT = ['inv_divergence_mean','inv_neighbor_alu_density_w1000','inv_whole_paired_fraction','inv_whole_stem_opening_runs']
COMP = ['comp_target_same','comp_partner_same','comp_either_same','comp_both_same','comp_between_n']
ARM = ['arm1_same','arm2_same','between_n']
ID = ['example_id','context','pair_id','pair_local_key','label','development_fold']
NS = 5000
def read(p):
    return json.loads(p.read_text())
def save(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n')
def check(ok,*args):
    if not ok: raise ValueError(args)
def pool(fn,args):
    with ProcessPoolExecutor(max_workers=min(len(args),5)) as ex:
        return list(ex.map(fn,args))
def same(x,y):
    return np.array_equal(np.asarray(x),np.asarray(y))
def error(x,y):
    delta=float(np.abs(np.asarray(x,float)-np.asarray(y,float)).max())
    check(delta<=1e-12,'numeric mismatch',delta)
    return delta
def align(x,idx,key='example_id'):
    x=x.set_index(key,verify_integrity=True)
    check(len(x)==len(idx) and idx.is_unique and idx.isin(x.index).all(),key,'keys')
    return x.loc[idx].reset_index()
def inputs(t):
    return PIC/('combined/comparison' if t=='Combined' else 'tissues')
