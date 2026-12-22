"""Small CPU checkpoint test on development validation rows. No held-out inputs."""
import sys
import numpy as np
import pandas as pd
import torch
from prepare import WHOLE,MATCHED,ROOT,HERE,KEYS,S7,PIN,read,pinned,require
import evaluation as e
import readers

def run(which,directory):
    require(which in ('sequence','picture') and directory.isidentifier(),'replay options')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    receipt = read(HERE/directory/'receipt.json')
    inventory = read(pinned(HERE/directory/'candidate.json',receipt['hashes']['candidate.json']))
    spec = read(pinned(S7,PIN))
    f = readers.CLONE/'data/derived/site_master.parquet'
    parent = pd.read_parquet(pinned(f,spec['sha256'][str(f.relative_to(ROOT))]))
    require(set(parent.source_split)=={'train','valid'},'development only')
    inputs = WHOLE/'inputs'
    geometry = read(inputs/'geometry.json')
    banks = None
    if which=='picture':
        b = geometry['bank']
        banks = (np.load(pinned(HERE.parent/'picture_addin/combined/inputs'/b['path'],b['sha256']),mmap_mode='r'),
                 np.load(pinned(inputs/'window_pictures.npy',read(inputs/'render.json')['sha256']),mmap_mode='r'))
    for t in e.HUMAN:
        file = inputs/f'{t}_canonical.parquet'
        x = pd.read_parquet(pinned(file,geometry['files'][file.name]))
        w = x.loc[x.source_split.eq('valid')].head(8).reset_index(drop=True)
        require(len(w)==8,'sample size')
        q = e.align(w,parent[parent.example_id.isin(w.example_id)],KEYS)
        q['site_index'] = w.site_index
        q['gap_log1p'] = np.log1p(q.start2-q.end1)
        np.testing.assert_allclose(q.gap_log1p,w.gap_log1p,atol=1e-6,rtol=0)
        outputs = readers.score(t,q,w,inventory,banks)
        for (n,col),p in outputs.items():
            path = WHOLE/'models/final'/t/'inputs.parquet' if n=='human' else MATCHED/'models'/t/f'{n}_inputs.parquet'
            stored = pd.read_parquet(path).set_index('example_id').loc[w.example_id,col].to_numpy()
            # Compare in probability space, retaining the 1e-5 training replay tolerance.
            err = float(np.max(abs(e.expit(e.combine(p))-e.expit(stored))))
            require(err<=1e-5,(t,n,col,err))
            print(t,n,col,'max absolute probability error',err,flush=True)
    print('PASS',which)

if __name__=='__main__':
    run(*sys.argv[1:])
