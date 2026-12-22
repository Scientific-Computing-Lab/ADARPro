"""Frozen transforms and paired whole-duplex readouts shared by development and final fits."""
from lib import *
import ctypes as ct, tempfile, subprocess
from scipy.special import expit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
sys.path.insert(0,str(S))
import fit
from adarpro.models.residual import CS, best_f1_threshold
cfg=read(S/'run/features.json')
variants=spec['columns']
core=variants['human']
shared=variants['proposed_shared_no_gap']
scores=['graph_logit','cnn_logit','real_picture']
keys=ID[:-1]
def aligned(ref,x,cols=keys):
    check(len(ref)==len(x) and ref.example_id.is_unique,'count')
    z=x.set_index('example_id',verify_integrity=True).loc[ref.example_id].reset_index()
    match(ref,z,cols)
    return z
def frozen_apply(d,x):
    """Replay using only numerical parameters and training vocabulary."""
    parts=[]
    for col in d['raw']:
        if col not in d['vocabulary']:
            parts.append(x[col].to_numpy(dtype=float))
    for col,words in d['vocabulary'].items():
        for val in words:parts.append(x[col].eq(val).to_numpy(dtype=float))
    z=(np.column_stack(parts)-np.asarray(d['mean']))/np.asarray(d['scale'])
    check(np.isfinite(z).all(),'finite transform')
    return expit(z@np.asarray(d['coef'])+d['intercept'])
def learn(x,cols,mask,sel,seed):
    check(not set(x.loc[mask,'pair_id'])&set(x.loc[sel,'pair_id']),'leakage')
    cat=[c for c in cols if c in cfg['categorical']]
    num=[c for c in cols if c not in cat]
    check(not x[cols].isna().any().any(),'missing')
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=float).fit(x.loc[mask,cat])
    data=np.column_stack([x[num].to_numpy(float),enc.transform(x[cat])])
    labels=x.label.to_numpy()
    best=None
    for c in CS:
        pipeline=make_pipeline(StandardScaler(),LogisticRegression(C=c,penalty='l2',solver='liblinear',max_iter=5000,random_state=seed))
        pipeline.fit(data[mask],labels[mask])
        check(pipeline[-1].n_iter_[0]<5000,'convergence')
        q=pipeline.predict_proba(data[sel])[:,1]
        h,f=best_f1_threshold(labels[sel],q)
        if best is None or f>best[0]:best=f,h,c,pipeline
    f,h,c,model=best
    d=dict(raw=cols,vocabulary=dict(zip(cat,enc.categories_)),mean=model[0].mean_,scale=model[0].scale_,
           coef=model[-1].coef_[0],intercept=float(model[-1].intercept_[0]),C=float(c),threshold=float(h),
           selection_f1=float(f),seed=seed,train=int(mask.sum()),selection=int(sel.sum()))
    p=model.predict_proba(data)[:,1]
    replay=frozen_apply(d,x)
    check(np.max(np.abs(p-replay))<1e-12 and np.array_equal(p>=h,replay>=h),'export')
    return d,p
def verify_job(i):
    path=B/'jobs'/str(i)/'result'
    receipt=read(path/'receipt.json')
    check(receipt['task']==tasks[i] and receipt['epochs']==int(tasks[i]['epochs']) and receipt['selection_replay']<=1e-5,i)
    for name,h in receipt['hashes'].items():pin(path/name,h)
    return path,receipt
def average_jobs(ref,t,arm,k,column='probability'):
    chosen=[int(d['slot']) for d in tasks if d['arm']==arm and d['tissue']==t and d['outer']==str(k)]
    check(len(chosen)==5,arm)
    out={}
    for i in chosen:
        key=str(i)
        used=read(LOG/'preflight.json')['reused']
        if key in used:
            item=used[key]
            check(arm=='short_graph' and t==item['context'] and item['seed']==int(tasks[i]['seed']),'reused slot')
            pin(ROOT/item['checkpoint'],item['sha256'])
            file=B/'models'/item['scores']
            pin(file,item['score_hash'])
        else:
            folder,r=verify_job(i)
            file=folder/'scores.parquet'
        g=aligned(ref,pd.read_parquet(file),ID)
        check(g[column].between(0,1).all(),(i,column))
        out[key]=g[column].to_numpy()
    return fit.gap.logit(fit.gap.average_probabilities(list(out.values()))),list(out)
