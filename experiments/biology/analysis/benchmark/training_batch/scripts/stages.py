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
def bank():
    temp=tempfile.TemporaryDirectory(dir='/tmp')
    so=Path(temp.name)/'metrics.so'
    subprocess.run(['gcc','-O3','-shared','-fPIC',str(S/'metrics.c'),'-o',str(so)],check=True)
    fit.evaluate=ct.CDLL(str(so)).evaluate
    fit.evaluate.restype=None
    fit.evaluate.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
    temp.cleanup()
    f=S/'run/draws.npz'
    pin(f,read(S/'competition_split/run/inputs.json')[str(f)])
    return dict(np.load(f))
def metrics(t,arm,p,draws,root,models):
    path=root/arm
    path.mkdir(exist_ok=True)
    check(p.example_id.is_unique and np.array_equal(p.prediction,p.probability>=p.threshold),'score')
    table,err=fit.bootstrap(p,draws)
    frame(path/'oof.parquet',p)
    np.save(path/'bootstrap.npy',table[1:])
    save(path/'models.json',models)
    fp=int(((p.prediction==1)&(p.label==0)).sum())
    fn=int(((p.prediction==0)&(p.label==1)).sum())
    result=dict(context=t,arm=arm,n=len(p),fp=fp,fn=fn,errors=fp+fn,**dict(zip(fit.METRICS,table[0])))
    save(path/'result.json',dict(**result,bootstrap_check=err,hashes={n:sha(path/n) for n in ['oof.parquet','models.json','bootstrap.npy']}))
    print(t,arm,'verified',flush=True)
    return result,table
def summarize(root,arms,contrasts):
    rows=[]; intervals=[]; tables={}
    for arm in arms:
        tables[arm]={}
        for t in T:
            path=root/t/arm
            d=read(path/'result.json')
            for n,h in d.pop('hashes').items():pin(path/n,h)
            rows.append(d)
            tables[arm][t]=np.vstack(([d[c] for c in fit.METRICS],np.load(path/'bootstrap.npy')))
        tables[arm]['mean']=np.mean(list(tables[arm].values()),axis=0)
    for a,b in contrasts:
        for t in T+['mean']:
            delta=tables[a][t]-tables[b][t]
            for j,m in enumerate(fit.METRICS):
                lo,hi=np.quantile(delta[1:,j],[.025,.975])
                intervals.append(dict(context=t,model=a,reference=b,metric=m,difference=delta[0,j],lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(root/'metrics.csv',index=False)
    pd.DataFrame(intervals).to_csv(root/'paired.csv',index=False)
    save(root/'complete.json',{f:sha(root/f) for f in ['metrics.csv','paired.csv']})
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
        folder,r=verify_job(i)
        g=aligned(ref,pd.read_parquet(folder/'scores.parquet'),ID)
        out[str(i)]=g[column].to_numpy()
    return fit.gap.logit(fit.gap.average_probabilities(list(out.values()))),list(out)
