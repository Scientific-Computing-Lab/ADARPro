"""Fixed-prediction paired resampling with the pilot's linked units shared across tissues."""
from design import *
import tempfile,subprocess,ctypes as ct
from scipy.stats import rankdata
def score(t):
    root=R/t
    keys=pd.read_parquet(root/'keys.parquet')
    bank=dict(np.load(R/'draws.npz'))
    units=keys.linked_match_weight_unit.to_numpy(str)
    ids=np.searchsorted(bank['ids'],units)
    check(same(bank['ids'][ids],units),'units')
    W=np.vstack([np.ones(len(bank['ids'])),bank['weights']])
    x=pd.read_parquet(OUT/t/'features.parquet')
    use=x.example_id.isin(keys.example_id)
    x=x[use].reset_index(drop=True)
    bases=[pd.read_parquet(OUT/t/f'base_{k}.parquet')[use].reset_index(drop=True) for k in FOLDS]
    donors=pd.read_parquet(root/'donors.parquet')
    arms=pd.read_parquet(R/'arm_features.parquet')
    arms=arms[arms.context==t]
    stats=[];checks=[];bundle={}
    for name in MODELS:
        p=pd.read_parquet(root/f'{name}.parquet')
        check(x[ID].equals(p[ID]) and same(keys.example_id,p.example_id),'roster')
        for k,m in enumerate(read(root/f'{name}.json')):
            tr=~x.development_fold.isin([k,(k+1)%5])
            te=x.development_fold==k
            check(m['raw']==(C if name=='reference' else C+FIELDS),'inputs')
            check(m['train_rows']==tr.sum() and m['outer_fold']==k and m['inner_fold']==(k+1)%5,'roles')
            vals={}
            if name!='reference':
                donor=x.pair_id
                if name!='aei':
                    lookup=donors[(donors.model==name)&(donors.k==k)].set_index('pair_id',verify_integrity=True).donor
                    donor=donor.map(lookup)
                    check(same(donor.map(x.drop_duplicates('pair_id').set_index('pair_id').development_fold),x.development_fold),'donor')
                source=arms[arms.outer==k].set_index(['pair_id','arm'],verify_integrity=True).predicted
                for c,a in zip(FIELDS,[keys.target_arm,3-keys.target_arm]):
                    vals[c]=source.loc[pd.MultiIndex.from_arrays([donor,a])].to_numpy()
            mat=[vals[c] if c in vals else (bases[k] if c in bases[k] else x)[c].to_numpy(float) for c in m['raw'] if c not in m['vocabulary']]
            for c,levels in m['vocabulary'].items():
                check(sorted(x.loc[tr,c].unique())==levels,'categories')
                mat.extend((x[c].to_numpy()==v).astype(float) for v in levels)
            a=np.column_stack(mat)
            sd=a[tr].std(axis=0)
            check(np.allclose(a[tr].mean(0),m['mean'],atol=1e-10,rtol=1e-10) and np.allclose(np.where(sd<1e-12,1,sd),m['scale'],atol=1e-10,rtol=1e-10),'scale')
            pred=expit(((a[te]-m['mean'])/m['scale'])@m['coef']+m['intercept'])
            mismatch=error(pred,p.probability[te])
            check(same(pred>=m['threshold'],p.prediction[te]) and p.threshold[te].eq(m['threshold']).all(),'calls')
            checks.append(dict(context=t,model=name,outer=k,rows=te.sum(),replay_error=mismatch))
        boot,delta=fit.bootstrap(p.assign(pair_id=units),bank)
        y=p.label.to_numpy(int);calls=p.prediction.to_numpy(int)
        fn=(1-calls)*y;fp=calls*(1-y)
        def aggregate(v): return W@np.bincount(ids,weights=v,minlength=W.shape[1])
        denom=aggregate(np.ones(len(y)))
        fns,fps=aggregate(fn),aggregate(fp)
        npos=y.sum()
        error((rankdata(p.probability)[y==1].sum()-npos*(npos+1)/2)/(npos*(len(y)-npos)),boot[0,0])
        error(2*(npos-fn.sum())/(npos+calls.sum()),boot[0,1])
        bundle[name]=np.column_stack([boot,(fps+fns)/denom])
        stats.append(dict(tissue=t,model=name,n=len(y),positive=npos,FN=fn.sum(),FP=fp.sum(),mistakes=(fn+fp).sum(),
                          AUROC=boot[0,0],F1=boot[0,1],sklearn_check=delta))
    bundle['mean_shuffle']=np.mean([bundle[n] for n in MODELS[2:]],axis=0)
    np.savez_compressed(root/'bootstrap.npz',**bundle)
    print(t,'complete',flush=True)
    return stats,checks

def summarize(data):
    df=pd.DataFrame(sum([r[0] for r in data],[]))
    ck=pd.DataFrame(sum([r[1] for r in data],[]))
    check(len(ck)==120 and ck.rows.sum()==58516*6,'count')
    df.to_csv(R/'scores.csv',index=False);ck.to_csv(R/'reconstruction.csv',index=False)
    stacks={t:dict(np.load(R/t/'bootstrap.npz')) for t in TISSUES}
    stacks['mean']={k:np.mean([s[k] for s in stacks.values()],axis=0) for k in stacks[TISSUES[0]]}
    contrasts=[];metrics=['AUROC','F1','AUPRC','Brier','error_rate']
    for t,s in stacks.items():
        refs=['reference','mean_shuffle']+MODELS[2:]
        diffs=np.stack([100*(s['aei']-s[r]) for r in refs])
        simultaneous=np.quantile(np.max(abs(diffs[:2,1:]-diffs[:2,:1]),axis=0),.95,axis=0)
        for j,r in enumerate(refs):
            low,high=np.quantile(diffs[j,1:],[.025,.975],axis=0)
            for h,m in enumerate(metrics):
                est=diffs[j,0,h]
                contrasts.append(dict(tissue=t,reference=r,metric=m,reference_value=s[r][0,h],aei_value=s['aei'][0,h],
                    pp=est,lo=low[h],hi=high[h],sim_lo=est-simultaneous[h] if j<2 else np.nan,sim_hi=est+simultaneous[h] if j<2 else np.nan))
    results=pd.DataFrame(contrasts);results.to_csv(R/'contrasts.csv',index=False)
    print(df[df.model.isin(MODELS[:2])].to_string(index=False))
    print(results[(results.tissue=='mean')&results.reference.isin(['reference','mean_shuffle'])].round(6).to_string(index=False))
    print(df.groupby('model')[['n','FN','FP','mistakes']].sum())
    print('Max reconstruction error',ck.replay_error.max())
if __name__=='__main__':
    check(len(pd.read_csv(R/'augmented_checks.csv'))==100,'fits')
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        so=Path(tmp)/'metrics.so'
        subprocess.run(['gcc','-Wall','-Werror','-O3','-shared','-fPIC',str(HERE/'metrics.c'),'-o',str(so)],check=True)
        fit.evaluate=ct.CDLL(str(so)).evaluate
        fit.evaluate.restype=None;fit.evaluate.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
        summarize(pool(score,TISSUES))
