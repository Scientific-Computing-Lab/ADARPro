"""Frozen prediction and paired analysis on explicitly supplied tables. No data loaders."""
from pathlib import Path
import ctypes as ct
import subprocess
import tempfile
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score, brier_score_loss

HERE = Path(__file__).resolve().parent
C_SOURCE = HERE.parent / 'second_stage/metrics.c'
HUMAN = {'Artery': (4792,151), 'Brain': (4566,148), 'Liver': (4150,130),
         'MuscleSkeletal': (1425,140), 'Combined': (4864,179)}
ANIMAL = {'Octopus':1678, 'Ptychodera':1634, 'Strongylocentrotus':1493}
CONTRASTS = [('human','AdarEdit'), ('human','equal3'), ('B','A'), ('C','B'), ('C','A')]
TRANSFER = [('transfer','artery_reference'), ('transfer','own_reference')]
ID = ['example_id','context','pair_id','pair_local_key','label']
READERS = ['graph_logit','cnn_logit','real_picture']
METRICS = ['auroc','f1','auprc','brier']
GRID = np.linspace(0.1,0.9,33)

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def align(base, other, keys=ID):
    """Join by immutable example ID, then verify all secondary keys and labels."""
    for x in (base,other):
        require(x.example_id.is_unique and not x[keys].isna().any().any(), 'missing or duplicate keys')
    require(len(base)==len(other) and other.example_id.isin(base.example_id).all(),'different sites')
    z = other.set_index('example_id').loc[base.example_id].reset_index()
    for c in keys:
        require(np.array_equal(base[c],z[c]), 'mismatch in '+c)
    return z

def combine(p):
    """Match the original five-seed mean in log odds, including the roundtrip."""
    a = np.array(p,dtype=float)
    require(a.ndim==2 and len(a)==5 and ((0<=a)&(a<=1)).all(),'five probabilities')
    eps = np.finfo(float).eps
    def logit(z):
        z = np.clip(z,eps,1-eps)
        return np.log(z/(1-z))
    return logit(1/(1+np.exp(-logit(a).mean(axis=0))))

def equal3(x):
    z = x[READERS].to_numpy(float)
    require(np.isfinite(z).all(),'reader logits')
    return 1/(1+np.exp(-z.mean(axis=1)))

def predict(d,x):
    cats = d['vocabulary']
    require(len(set(d['raw']))==len(d['raw']) and set(cats)<=set(d['raw']),'feature order')
    require(not x[d['raw']].isna().any().any(),'incomplete features')
    cols = [x[c].to_numpy(float) for c in d['raw'] if c not in cats]
    cols.extend(x[c].eq(w).to_numpy(float) for c,words in cats.items() for w in words)
    a = np.column_stack(cols)
    require(all(len(d[k])==a.shape[1] for k in ['mean','scale','coef']),'transform width')
    require((np.asarray(d['scale'])>0).all(),'invalid scale')
    z = (a-d['mean'])/d['scale']
    require(np.isfinite(z).all(),'nonfinite features')
    return expit(z@np.asarray(d['coef'])+d['intercept'])

def scored(x,p,h):
    require(np.isfinite(h) and 0<=h<=1 and len(p)==len(x),'bad threshold or length')
    return x[ID].reset_index(drop=True).assign(probability=np.asarray(p),threshold=h,
                                                prediction=(np.asarray(p)>=h).astype(int))

def validate(x,context):
    require(len(x)>0 and x.context.eq(context).all() and set(x.label)=={0,1},'context or class')
    require(x.example_id.is_unique and not x[ID].isna().any().any(),'missing or duplicate keys')
    require(x.threshold.nunique()==1 and x.threshold.between(0,1).all(),'threshold')
    require(x.probability.between(0,1).all(),'score range')
    require(np.array_equal(x.prediction,x.probability>=x.threshold),'call disagreement')

def standard(y,p,c,w=None):
    return np.array([roc_auc_score(y,p,sample_weight=w),f1_score(y,c,sample_weight=w),
                     average_precision_score(y,p,sample_weight=w),brier_score_loss(y,p,sample_weight=w)])

def engine():
    with tempfile.TemporaryDirectory(dir='/tmp') as directory:
        lib = str(Path(directory)/'paired.so')
        subprocess.run(['gcc','-O3','-shared','-fPIC',str(C_SOURCE),'-o',lib],check=True)
        fn = ct.CDLL(lib).evaluate
        fn.argtypes = [ct.c_int]*3+[ct.c_void_p]*7
        fn.restype = None
        return fn

def resamples(ids,n,rng):
    k = len(ids)
    require(k>1 and n>0,'too few clusters')
    weights = np.ones((n+1,k),dtype=np.int32)
    for j in range(1,n+1):
        weights[j] = np.bincount(rng.integers(k,size=k),minlength=k)
    return weights

def metrics(fn,x,ids,weights):
    """One row per draw, including observed data at row zero. Ties stay together."""
    k = len(ids)
    require(weights.shape[1]==k and weights.dtype==np.int32 and weights.flags.c_contiguous
            and (weights>=0).all() and (weights.sum(axis=1)==k).all() and (weights[0]==1).all(),'weights')
    a = x.sort_values('probability',ascending=False,kind='stable')
    ix = pd.Index(ids).get_indexer(a.pair_id)
    require((ix>=0).all() and (ix<k).all(),'cluster index')
    y,p,c = (a[col].to_numpy(dtype=dt) for col,dt in [('label',int),('probability',float),('prediction',int)])
    ends = np.r_[p[:-1]!=p[1:],True]
    data = [np.ascontiguousarray(v,dtype=np.int32) for v in (weights,ix,y,c,ends)]
    out = np.empty((len(weights),4))
    data.extend([np.ascontiguousarray((p-y)**2),out])
    fn(len(x),len(weights),k,*[ct.c_void_p(v.ctypes.data) for v in data])
    require(np.isfinite(out).all() and out.min()>=0 and out.max()<=1+1e-12,'undefined draw')
    for j in {0,1,len(weights)//2,len(weights)-1}:
        np.testing.assert_allclose(out[j],standard(y,p,c,weights[j,ix]),atol=1e-12,rtol=0)
    return out

def analyse(groups,animal=False,*,dry=False,n=None):
    """Input is context -> model -> identified score table. Animal pair_id must be region ID."""
    design = ANIMAL if animal else HUMAN
    contrasts = TRANSFER if animal else CONTRASTS
    require(set(groups)==set(design),'unexpected contexts')
    require(dry or n is None,'resample override outside rehearsal')
    rng = np.random.default_rng(20261117 if animal else 20260821)
    draws = n or (2000 if animal else 5000)
    models = sorted({m for pair in contrasts for m in pair})
    require(all(set(data)==set(models) for data in groups.values()),'model inventory')
    fn = engine()
    rows,intervals,tables = [],[],{}
    if not animal:
        ids = np.unique(np.concatenate([groups[t]['human'].pair_id.to_numpy() for t in design]))
        require(dry or len(ids)==179,'human union')
        weights = resamples(ids,draws,rng)
    for t,expected in design.items():
        data = groups[t]
        base = data[models[0]]
        if animal:
            ids = np.unique(base.pair_id)
            weights = resamples(ids,draws,rng)
            require(dry or len(base)==expected,'animal count')
        else:
            require(dry or (len(base),base.pair_id.nunique())==expected,'human counts')
        for m in models:
            x = align(base,data[m])
            validate(x,t)
            z = metrics(fn,x,ids,weights)
            tables[t,m] = z
            fp = int(((x.prediction==1)&(x.label==0)).sum())
            fn_count = int(((x.prediction==0)&(x.label==1)).sum())
            rows.append(dict(context=t,model=m,n=len(x),clusters=x.pair_id.nunique(),
                             positives=int(x.label.sum()),threshold=x.threshold.iloc[0],
                             fp=fp,fn=fn_count,errors=fp+fn_count,**dict(zip(METRICS,z[0]))))
    contexts = list(design)
    if not animal:
        for m in models:
            z = np.mean([tables[t,m] for t in design],axis=0)
            tables['mean',m] = z
            rows.append(dict(context='mean',model=m,**dict(zip(METRICS,z[0]))))
        contexts.append('mean')
    for t in contexts:
        for m,ref in contrasts:
            d = tables[t,m]-tables[t,ref]
            for j,metric in enumerate(METRICS):
                lo,hi = np.quantile(d[1:,j],[.025,.975])
                intervals.append(dict(context=t,model=m,reference=ref,metric=metric,
                                      difference=d[0,j],lo=lo,hi=hi))
    return pd.DataFrame(rows),pd.DataFrame(intervals),tables
