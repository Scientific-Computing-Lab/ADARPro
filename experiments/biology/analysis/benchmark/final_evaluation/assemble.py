"""Join explicitly prepared reader outputs to frozen features, then match labeled tables."""
import numpy as np
import pandas as pd
import evaluation as e
from prepare import ROOT,read,pinned,require,S7,PIN

KEYS = e.ID[:-1]

def seed_frame(x,outputs):
    require(x.example_id.is_unique,'reader IDs')
    z = x[KEYS].reset_index(drop=True).copy()
    for (arm,reader),matrix in outputs.items():
        require(np.shape(matrix)==(5,len(z)),'seed matrix')
        for i,p in enumerate(matrix):
            z[f'{arm}_{reader}_{i}'] = p
    return z

def predict(inventory,t,features,sequence,picture,animal=False):
    """All four inputs are label-free. Features are keyed by human and A, or transfer."""
    require(all('label' not in x for x in [*features.values(),sequence,picture]),'labels before freeze')
    training = 'Artery' if animal else t
    require(t in (e.ANIMAL if animal else e.HUMAN),'case')
    registry = inventory['stages'][training]
    spec = read(pinned(S7,PIN))
    require(inventory['s7']==PIN,'model design')
    primary = 'transfer' if animal else 'human'
    base = features[primary].reset_index(drop=True)
    require(base.context.eq(t).all(),'roster')
    seq,pic = (e.align(base,x,KEYS) for x in (sequence,picture))
    result = base[KEYS].copy()
    for name in (['transfer'] if animal else ['human','A','B','C']):
        reg = registry[name]
        d = read(pinned(ROOT/reg['file'],reg['sha256']))
        schema = {'human':'human','transfer':'proposed_artery_transfer'}.get(name,'proposed_shared_no_gap')
        require(d['raw']==spec['columns'][schema] and reg['threshold']==d['threshold'],'frozen stage')
        features_for_arm = features[primary if name==primary else 'A']
        x = e.align(base,features_for_arm,KEYS)
        for col in e.READERS:
            source = pic if col=='real_picture' else seq
            arm = 'human' if animal else name
            x[col] = e.combine([source[f'{arm}_{col}_{i}'] for i in range(5)])
        result[name] = e.predict(d,x)
        if name=='human':
            result['equal3'] = e.equal3(x)
    return result

def labeled(inventory,frozen,truth,refs,animal=False):
    """Consume a verified pre-label table and separate exact-key reference scores."""
    t = truth.context.iat[0]
    stages = inventory['stages']['Artery' if animal else t]
    names = ['transfer'] if animal else ['human','equal3','A','B','C']
    require(set(refs)==({'artery_reference','own_reference'} if animal else {'AdarEdit'}),'comparators')
    require(set(frozen.columns)==set(KEYS+names),'prediction inventory')
    x = e.align(truth,frozen,KEYS)
    out = {n:e.scored(truth,x[n],stages[n]['threshold']) for n in names}
    for n,y in refs.items():
        out[n] = e.align(truth,y)
    for z in out.values():
        e.validate(z,t)
    return out

def report(groups,out,animal=False):
    """Preserve inputs, shared-draw metrics and paired differences in a fresh directory."""
    out.mkdir()
    rows,paired,tables = e.analyse(groups,animal=animal)
    for t,models in groups.items():
        for name,x in models.items():
            x.to_parquet(out/f'{t}_{name}.parquet',index=False)
    np.savez_compressed(out/'resampled_metrics.npz',**{f'{t}_{m}':z for (t,m),z in tables.items()})
    rows.to_csv(out/'metrics.csv',index=False)
    paired.to_csv(out/'paired.csv',index=False)
