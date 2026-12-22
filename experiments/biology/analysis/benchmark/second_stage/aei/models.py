"""Verify the current stage on the restricted roster, then refit with paired AEIs or shuffles."""
from design import *
def endpoint(arg):
    t,names=arg
    start=time.monotonic()
    root=R/t
    keys=pd.read_parquet(root/'keys.parquet')
    x=pd.read_parquet(OUT/t/'features.parquet')
    use=x.example_id.isin(keys.example_id)
    x=x[use].reset_index(drop=True)
    check(same(keys.example_id,x.example_id),'roster')
    a=pd.read_parquet(R/'arm_features.parquet')
    a=a[a.context==t]
    values={n:[] for n in names};models={n:[] for n in names}
    audit=[];donors=[]
    for k in FOLDS:
        b=pd.read_parquet(OUT/t/f'base_{k}.parquet')[use].reset_index(drop=True)
        check(b[ID].equals(x[ID]),'scores')
        error(x[GAP],b.gap)
        outer=x.development_fold.eq(k)
        if 'reference' in names:
            ref=M/t/f'sensitivity{k}'
            prev=pd.read_parquet(ref/'predictions.parquet',columns=ID+['C'])
            with gzip.open(ref/'fits.json.gz','rt') as f:old=json.load(f)
            refm=next(m for m in old['models'] if m['inputs']==C)
        mat=a[a.outer==k].pivot(index='pair_id',columns='arm',values='predicted')[[1,2]].sort_index()
        folds=x.drop_duplicates('pair_id').set_index('pair_id').loc[mat.index,'development_fold']
        check(len(mat)==x.pair_id.nunique() and mat.notna().all().all(),'AEI')
        for n in names:
            table=x
            raw=C
            if n!='reference':
                d=mat.index.to_numpy().copy()
                if n!='aei':
                    rng=np.random.default_rng([20261220,TISSUES.index(t),MODELS.index(n)])
                    for j in FOLDS:
                        ids=folds.to_numpy()==j
                        d[ids]=rng.permutation(d[ids])
                    check(same(folds.loc[d],folds) and same(np.sort(d),mat.index),'donor integrity')
                    donors.append(pd.DataFrame(dict(model=n,k=k,pair_id=mat.index,donor=d)))
                v=mat.loc[d].set_axis(mat.index).loc[x.pair_id].to_numpy()
                target=keys.target_arm.to_numpy(int)-1
                i=np.arange(len(x))
                table=x.assign(target_AEI=v[i,target],partner_AEI=v[i,1-target])
                raw=C+FIELDS
            p,m=fit.fit_one(t,k,b,table,raw,dist.cfg)
            check(p[ID].reset_index(drop=True).equals(x.loc[outer,ID].reset_index(drop=True)),'outer')
            dev=0
            if n=='reference':
                check(prev[ID].equals(p[ID].reset_index(drop=True)) and m['C']==refm['C'] and m['threshold']==refm['threshold'],'reference')
                dev=float(abs(p.probability.to_numpy()-prev.C.to_numpy()).max())
                check(dev<1e-9 and same(p.prediction,prev.C>=refm['threshold']),'reference replay',dev)
            audit.append(dict(tissue=t,fold=k,arm=n,n=len(p),reference_error=dev,coef_error=m['reconstruction_error'],penalty=m['C'],threshold=m['threshold']))
            values[n].append(p)
            models[n].append(m)
        print(t,k,names,round(time.monotonic()-start,1),flush=True)
    for n in names:
        out=align(pd.concat(values[n]),x.example_id)
        check(out[ID].equals(x[ID]),'keys')
        out.to_parquet(root/f'{n}.parquet',index=False)
        save(root/f'{n}.json',models[n])
    if donors:pd.concat(donors,ignore_index=True).to_parquet(root/'donors.parquet',index=False)
    return audit
if __name__=='__main__':
    for name,models in [('reference',MODELS[:1]),('augmented',MODELS[1:])]:
        results=pool(endpoint,[(t,models) for t in TISSUES])
        df=pd.DataFrame(sum(results,[]))
        check(len(df)==len(models)*20 and df.n.sum()==len(models)*58516,'fold counts')
        df.to_csv(R/f'{name}_checks.csv',index=False)
        print(name,'verified',flush=True)
