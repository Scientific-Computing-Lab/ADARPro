"""Reproduce S7 model C before fitting reduced development stages."""
from stages import *
from multiprocessing import Pool
root=B/'models/controls'
omit={k:[('gap' if c=='inv_genomic_gap_log1p' else c) for c in v] for k,v in cfg['families'].items()}
omit.update({c:[c] for c in scores})
omit['same_orientation']=core[-4:]
arms={'S7':core,'scores_only':scores,'compact':variants['compact'],'equal':scores}
for name,drop in omit.items():
    check(set(drop)<=set(core),name)
    arms['omit_'+name]=[c for c in core if c not in drop]
check(arms['omit_same_orientation']==variants['reference'],'reference')
def run(t):
    target=root/t
    target.mkdir(exist_ok=True)
    path=S/'run'/t
    frozen(path/'features.parquet')
    x=pd.read_parquet(path/'features.parquet')
    pins=read(S/'competition_split/run/inputs.json')
    base=[]
    for k in range(5):
        f=path/f'base_{k}.parquet'
        pin(f,pins[str(f)])
        b=pd.read_parquet(f)
        match(x,b,keys)
        base.append(b)
    draws=bank()
    prior={'S7':S/'competition_split/run'/t/'distance','scores_only':path/'scores',
           'compact':S/'distance_comparison/run'/t,'omit_same_orientation':path/'full'}
    for name,cols in arms.items():
        if (target/name/'result.json').exists():continue
        folds=[];models=[]
        for k,b in enumerate(base):
            if name=='equal':
                p=expit(b[scores].mean(axis=1).to_numpy())
                inner=b.development_fold.eq((k+1)%5)
                threshold,_=best_f1_threshold(b.label.to_numpy()[inner],p[inner])
                fold=b[keys].assign(probability=p,threshold=threshold,prediction=(p>=threshold).astype(int)).loc[b.development_fold.eq(k)]
                d=dict(raw=cols,weights=[1/3]*3,threshold=threshold,outer_fold=k)
            else:
                fold,d=fit.fit_one(t,k,b,x,cols,cfg)
                check(d['niter']<5000,name)
            folds.append(fold)
            models.append(d)
        p=aligned(x,pd.concat(folds))
        if name in prior:
            orig=aligned(x,pd.read_parquet(prior[name]/'oof.parquet'))
            check(np.array_equal(p.prediction,orig.prediction) and np.max(np.abs(p.probability-orig.probability))<=1e-12,(t,name))
        metrics(t,name,p,draws,target,models)
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    save(root/'definitions.json',arms)
    with Pool(5) as pool:pool.map(run,T)
    summarize(root,arms,[('S7',a) for a in arms if a!='S7']+[('scores_only','equal')])
