"""Descriptive S14 contrasts. No diagnostic annotations or outcomes enter the model selection."""
from design import *
from scipy.stats import false_discovery_control
import warnings
def panel(df,sub,case,design,weights,pids):
    a=df.loc[sub].to_numpy(float)
    pid=pids[sub]
    case=case[sub]
    w=weights[:,np.unique(pid)]
    local=np.unique(pid,return_inverse=True)[1]
    z=design[sub]
    # Fit the nuisance projection once, as in the archived S14 analysis.
    res=np.full_like(a,np.nan)
    for i in range(a.shape[1]):
        keep=np.isfinite(a[:,i])
        if keep.sum()>=z.shape[1]+2:
            y=a[keep,i];x=z[keep]
            res[keep,i]=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    def stats(c):
        ok=np.isfinite(res[c])
        g=np.nan_to_num(res[c])
        block=np.zeros((w.shape[1],a.shape[1]*3))
        np.add.at(block,local[c],np.column_stack([ok,g,g*g]))
        n,s,ss=np.hsplit(w@block,3)
        return n,s/n,ss-s*s/n
    with np.errstate(divide='ignore',invalid='ignore'):
        n,m,v=stats(case);b,q,u=stats(~case)
        sd=np.sqrt((v+u)/(n+b-2))
        d=(m-q)/sd
        d[(sd<1e-9)|(n<3)|(b<3)]=np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        lo,hi=np.nanpercentile(d[1:],[2.5,97.5],axis=0)
    valid=np.isfinite(d[1:]).sum(0)
    p=np.minimum(1,2*(1+np.minimum((d[1:]>=0).sum(0),(d[1:]<=0).sum(0)))/(valid+1))
    # Rare indicator levels lack stable, interpretable shifts even in large panels.
    scarce=np.array([min(np.sum(a[:,j]==0),np.sum(a[:,j]==1))<10 if set(a[np.isfinite(a[:,j]),j])<={0.,1.} else False for j in range(a.shape[1])])
    sparse=(n[0]<20)|(b[0]<20)|(valid<.95*NS)|scarce|~np.isfinite(d[0])
    p[sparse]=1
    return pd.DataFrame(dict(feature=df.columns,n_case=n[0].astype(int),n_control=b[0].astype(int),d=d[0],lower=lo,upper=hi,valid_draws=valid,sparse=sparse,q=false_discovery_control(p)))
def run():
    bank=np.load(OUT/'draws.npz')
    weights=np.vstack([np.ones(len(bank['ids'])),bank['weights']])
    ann=pd.read_parquet(R/'diagnostic.parquet').set_index('example_id',verify_integrity=True)
    controls='plc_target_paired plc_nn_5p plc_nn_3p plc_local_gc plc_stem_len'.split()
    path=S14/'results/s14_features_full.parquet'
    dec=pd.read_parquet(path,columns=['example_id','plc_valid']+controls).set_index('example_id',verify_integrity=True)
    save(R/'decoys.json',dict(path=str(path),rows=len(dec),fields=['example_id','plc_valid']+controls,producer='S14/02_build_features.py and 02d_assemble.py',sha256=sha256(path),filter='development only, shifted positions'))
    out=[];stats=[];changes=[]
    for t in CONTEXTS:
        x=base(t);z=pd.read_parquet(R/t/'new.parquet')
        b=loadref(t,'B');c=loadref(t,'C')
        d=ann.loc[x.example_id]
        y=x.label.to_numpy().astype(bool)
        ids=np.searchsorted(bank['ids'],x.pair_id)
        dp=dec.loc[x.example_id].reset_index(drop=True)
        vals=pd.concat([x[old],z[new],dp[controls]],axis=1)
        features={}
        for col in vals:
            if col in cfg['categorical']+['partner']+controls[:3]:
                for level in sorted(vals[col].dropna().unique()):
                    if level=='none':continue
                    features[col+'='+str(level)]=vals[col].eq(level).to_numpy(float)
            else:
                features[col]=vals[col].to_numpy(float)
                if col in new and vals[col].isna().any():
                    features[col+'_missing']=np.isnan(features[col]).astype(float)
        df=pd.DataFrame(features)
        df.loc[dp.plc_valid==0,df.columns.str.startswith('plc_')]=np.nan
        u=d.editing_index.to_numpy(float)
        check(np.isfinite(u).all(),'editing')
        u=(u-u.mean())/u.std()
        arm=(d.arm_order=='target_arm_first').to_numpy(float)
        simple=np.column_stack([np.ones(len(arm)),arm])
        adjust=np.column_stack([simple,u,u*u,u**3])
        prob=b.probability.to_numpy()
        miss=b.prediction.to_numpy()!=y
        miss_c=c.prediction.to_numpy()!=y
        for key,cond in [('FN',y),('FP',~y)]:
            changes.append(dict(context=t,error=key,baseline=(cond&miss).sum(),corrected=(cond&miss&~miss_c).sum(),introduced=(cond&~miss&miss_c).sum(),remaining=(cond&miss_c).sum()))
            for name,mask,err in [('confident',cond&((prob<.1)|(prob>.9)),(prob>.9)!=y),('all',cond,miss)]:
                stats.append(dict(context=t,kind=name,contrast=key,errors=(err&mask).sum(),correct=(~err&mask).sum(),duplexes=len(np.unique(ids[err&mask]))))
                out.append(panel(df,mask,err,adjust,weights,ids).assign(context=t,kind=name,contrast=key))
        out.append(panel(df,np.ones(len(x),bool),y,simple,weights,ids).assign(context=t,kind='all',contrast='edited'))
        print(t,'done',flush=True)
    results=pd.concat(out)
    results.to_csv(R/'errors.csv',index=False)
    pd.DataFrame(stats).to_csv(R/'counts.csv',index=False)
    pd.DataFrame(changes).to_csv(R/'changes_B_C.csv',index=False)
    for mode in ['confident','all']:
        for kind in ['FN','FP']:
            a=results.query('kind==@mode and contrast==@kind and not sparse')
            tab=a.pivot(index='feature',columns='context',values='d').dropna()
            tab=tab.assign(mean=tab.mean(axis=1)).sort_values('mean',key=abs,ascending=False)
            tab.to_csv(R/f'{mode}_{kind}.csv')
            print(mode,kind,tab.head(7).round(3))
if __name__=='__main__':run()
