"""L2 logistic regression. Reuse standardized columns, fits and vectorized threshold counts within one split."""
from design import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from adarpro.models.residual import CS,THRESHOLDS
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from functools import lru_cache
import gzip
def label(f):return f.replace('+','_')
def arms():
    out={'B':B,'C':C}
    for ref,cols in [('B',B),('C',C)]:
        for family,add in {'all':new,**newfam}.items():
            for s in ['','sh_']:out[ref+'_'+s+family]=cols+[s+c for c in add]
    for f,v in families.items():
        out['drop_'+f]=[a for a in C+new if a not in v]
    for c in old+new:out['out_'+c]=[a for a in C+new if a!=c]
    return out
def encode(x,tr):
    blocks={};meta={}
    for name in C+new+['sh_'+c for c in new]:
        val=x[name]
        if name.removeprefix('sh_') in cfg['categorical']+['partner']:
            levels=sorted(val[tr].unique().tolist())
            matrix=(val.to_numpy()[:,None]==np.array(levels)).astype(float)
            meta[name]=dict(levels=levels)
        else:
            a=val.to_numpy(float)
            missing=~np.isfinite(a)
            if missing[tr].any():
                median=float(np.nanmedian(a[tr]))
                matrix=np.column_stack([np.where(missing,median,a),missing])
                meta[name]=dict(median=median)
            else:
                matrix=np.where(missing,np.mean(a[tr]),a)[:,None]
                meta[name]=dict(default=np.mean(a[tr]))
        blocks[name]=matrix
    return blocks,meta
def one(t,k,subset=False):
    tic=time.monotonic()
    root=R/t
    name=('sensitivity' if subset else 'primary')+str(k)
    dest=root/name
    if (dest/'complete.json').exists():return
    dest.mkdir(exist_ok=True)
    x=base(t); extra=pd.read_parquet(root/'new.parquet')
    b=pd.read_parquet(OUT/t/f'base_{k}.parquet')
    check(b[ID].equals(x[ID]) and extra[ID].equals(x[ID]),'roster')
    x=pd.concat([x,b[[c for c in B if c not in x]],extra[new+['sh_'+c for c in new]]],axis=1)
    if subset:x=x[~extra.exclude].reset_index(drop=True)
    fold=x.development_fold.to_numpy()
    tr=~np.isin(fold,[k,(k+1)%5]);iv=fold==(k+1)%5;te=fold==k
    yt,yv=x.label.to_numpy()[tr],x.label.to_numpy()[iv]
    mat,meta=encode(x,tr)
    num=[c for c in mat if 'levels' not in meta[c]]
    cat=[c for c in mat if c not in num]
    # Keep the regularization grid order and fit all numerical preprocessing on the three fit folds.
    order=num+cat
    raw=np.concatenate([mat[c] for c in order],axis=1)
    ix=np.cumsum([0]+[mat[c].shape[1] for c in order])
    col={c:list(range(ix[i],ix[i+1])) for i,c in enumerate(order)}
    sc=StandardScaler().fit(np.asfortranarray(raw[tr]))
    z=sc.transform(raw)
    check(np.isfinite(z).all(),'scaled')
    save(dest/'transform.json',dict(columns=col,metadata=meta,mean=sc.mean_,scale=sc.scale_,k=k,train=tr.sum(),inner=iv.sum(),outer=te.sum()))
    zt,zv,zo=z[tr],z[iv],z[te]
    computed={};named={};outer={};selections={}
    pred=x.loc[te,ID].reset_index(drop=True)
    def learn(columns):
        key=tuple(columns)
        if key in computed:return computed[key]
        ids=sum([col[c] for c in columns if c in num]+[col[c] for c in columns if c in cat],[])
        a=zt[:,ids].copy(order='C');v=zv[:,ids].copy(order='C')
        best=None
        for C0 in CS:
            m=LogisticRegression(C=C0,penalty='l2',solver='liblinear',max_iter=5000,random_state=PNAS_SEEDS[0]+k).fit(a,yt)
            check(m.n_iter_[0]<5000,'convergence')
            p=m.predict_proba(v)[:,1]
            calls=p[:,None]>=THRESHOLDS
            f1=2*calls[yv==1].sum(axis=0)/(calls.sum(axis=0)+yv.sum())
            j=f1.argmax()
            if best is None or f1[j]>best[0]:best=(f1[j],C0,m,p,THRESHOLDS[j])
        f,c,m,p,h=best
        result=dict(inputs=list(columns),idx=ids,C=c,threshold=h,inner_f1=f,inner_auc=roc_auc_score(yv,p),coef=m.coef_[0],intercept=m.intercept_[0])
        computed[key]=result
        return result
    def add(n,cols):
        m=learn(cols)
        named[n]=m
        outer[n]=expit(zo[:,m['idx']]@m['coef']+m['intercept'])
        if n in ['B','C'] and not subset:
            prev=loadref(t,n).loc[te].reset_index(drop=True)
            check(pred[ID].equals(prev[ID]),'order')
            error(prev.threshold,m['threshold'])
            check(same(prev.prediction,outer[n]>=m['threshold']),n,t,k,'predictions')
            check(np.max(abs(outer[n]-prev.probability))<1e-9,n,t,k,'probs',np.max(abs(outer[n]-prev.probability)))
    for n,cols in arms().items():
        if subset and n.startswith(('drop_','out_')):continue
        add(n,cols)
        if n=='C_all':print(t,k,name,'B, C, 14, families so far',round(time.monotonic()-tic,2),flush=True)
    for prefix in ['','sh_']:
        full=C+[prefix+c for c in new]
        def reduced(f):
            return [c for c in full if c.removeprefix('sh_') not in families[f]]
        ranking=sorted(families,key=lambda f:(learn(reduced(f))['inner_auc'],f))
        options=[]
        for count in range(len(ranking)+1):
            kept=sum((families[f] for f in ranking[:count]),[])
            cols=[c for c in full if c in B or c.removeprefix('sh_') in kept]
            options.append(learn(cols))
        top=max(m['inner_auc'] for m in options)
        length=next(j for j,m in enumerate(options) if m['inner_auc']>=top-0.0001)
        n=prefix+'selected'
        selections[n]=dict(order=ranking,kept=ranking[:length],scores=[m['inner_auc'] for m in options],
                           removal_auroc=[learn(reduced(f))['inner_auc'] for f in ranking])
        add(n,options[length]['inputs'])
    pd.concat([pred,pd.DataFrame(outer)],axis=1).to_parquet(dest/'predictions.parquet',index=False)
    save(dest/'selection.json',selections)
    with gzip.open(dest/'fits.json.gz','wt') as f:
        json.dump(dict(named={n:m['inputs'] for n,m in named.items()},models=list(computed.values())),f,default=lambda x:x.tolist(),allow_nan=False)
    receipt=dict(context=t,fold=k,sensitivity=subset,variants=len(named),distinct=len(computed),seconds=time.monotonic()-tic)
    save(dest/'complete.json',receipt)
    print(receipt,flush=True)
def job(arg):return one(*arg)
if __name__=='__main__':
    check(len(pd.read_csv(R/'coverage.csv'))==70,'coverage')
    tasks=[(t,k,q) for q in (False,True) for k in FOLDS for t in CONTEXTS]
    pool(job,tasks)
