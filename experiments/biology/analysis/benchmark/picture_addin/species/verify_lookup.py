"""Independent, label-free test of the animal picture lookup and packed images, without any model."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
root=base/(sys.argv[1] if len(sys.argv)>1 else 'ready')
def check(ok):
    if not ok: raise ValueError('Picture or mapping mismatch')
def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
        return h.hexdigest()
meta=json.loads((root/'manifest.json').read_text())
for n,h in meta['outputs'].items():
    check(digest(root/n)==h)
index=pd.read_parquet(root/'s1_sites.parquet')
key=['species','split','line_no']
mapping=pd.read_parquet(root/'site_map.parquet').sort_values(key)
sites=pd.read_parquet(base.parents[2]/'species_transfer/results/s1_animal_rows.parquet',
                      columns=key+['sequence','local_position']).sort_values(key)
par=pd.read_parquet(base.parents[3]/'adarpro/short_context/cross_species/data/s04_species_structures_eterna.parquet',
                    columns=['pair_id','parent_sequence']).set_index('pair_id')
check(sites[key].reset_index(drop=True).equals(mapping[key].reset_index(drop=True)))
lookup={(r.pair_id,r.parent_local_position):r.site_index for r in index.itertuples()}
check(len(lookup)==len(index)==meta['unique_images'] and np.array_equal(index.site_index,np.arange(len(index))))
check(np.array_equal(mapping.site_index,[lookup[(r.pair_id,r.parent_local_position)] for r in mapping.itertuples()]))
check(np.array_equal(par.loc[mapping.pair_id,'parent_sequence'],sites.sequence))
check(np.array_equal(sites.local_position,mapping.parent_local_position))
check(mapping.site_index.nunique()==len(index))
a,b=[np.load(root/('pictures_puzzler_eterna'+s+'.npy'),mmap_mode='r',allow_pickle=False) for s in ('','_scrambled')]
check(a.dtype==b.dtype==np.uint8 and a.shape==b.shape==(len(index),7,160,20))
for j in range(0,len(a),128):
    intact=np.unpackbits(a[j:j+128],axis=-1)
    ctrl=np.unpackbits(b[j:j+128],axis=-1)
    check(np.array_equal(intact.sum((2,3)),ctrl.sum((2,3))))
    check(np.all(intact[:,[2,6],80,80]==1))
    check(np.any(intact!=ctrl,axis=(1,2,3)).all())
result={'script_sha256':digest(Path(__file__)),'rows':len(mapping),'bank_rows':len(index),
        'unique_test_images':int(mapping.loc[mapping.split=='test','site_index'].nunique()),
        'duplicate_physical_positions':int(mapping.site_index.duplicated().sum()),'hashes_and_pixel_checks':'pass'}
print(json.dumps(result,indent=2))
