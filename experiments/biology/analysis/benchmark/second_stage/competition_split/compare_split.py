"""Paired intervals over duplexes, equal-weight endpoint means, and consistency checks."""
from split import *
from scipy.stats import rankdata
from scipy.special import expit

names=['Distance alone','Distance vs shuffled','Count alone','Count vs shuffled',
       'Distance given count','Distance given count vs shuffled distance',
       'Count given distance','Count given distance vs shuffled count']
contexts=list(CONTEXTS)+['mean']
metrics=fit.METRICS
def check_models(t):
    x=pd.read_parquet(OUT/t/'features.parquet')
    bases=[pd.read_parquet(OUT/t/f'base_{k}.parquet') for k in FOLDS]
    bank=dict(np.load(OUT/'draws.npz'))
    idx=np.searchsorted(bank['ids'],x.pair_id)
    rep=np.repeat(np.arange(len(x)),bank['weights'][870,idx])
    audits=[]
    for a,extra in {**old,**new}.items():
        root=(OUT if a in old else DEST)/t/a
        p=pd.read_parquet(root/'oof.parquet')
        check(x[ID].equals(p[ID]),a,t)
        r=read(root/'result.json')
        draws=np.load(root/'bootstrap.npy')
        y,pred,prob=[p[c].to_numpy() for c in ('label','prediction','probability')]
        def direct(i):
            positive=y[i].sum()
            auroc=(rankdata(prob[i])[y[i]==1].sum()-positive*(positive+1)/2)/(positive*(len(i)-positive))
            return [auroc,2*(y[i]*pred[i]).sum()/(positive+pred[i].sum())]
        rank_err=error(direct(np.arange(len(x))),[r['auroc'],r['f1']])
        draw_err=error(direct(rep),draws[870,:2])
        models=read(root/'models.json')
        check(len(models)==5,'folds')
        for k,m in enumerate(models):
            check(m['raw']==ref+extra and m['outer_fold']==k and m['inner_fold']==(k+1)%5,'model')
            train=~x.development_fold.isin([k,(k+1)%5])
            test=x.development_fold==k
            check(m['train_rows']==train.sum() and (p.threshold[test]==m['threshold']).all(),'roles')
            z=[(bases[k][c] if c in bases[k] else x[c]).to_numpy(float) for c in m['raw'] if c not in m['vocabulary']]
            for c,vocab in m['vocabulary'].items():
                check(vocab==sorted(x.loc[train,c].unique()),'vocabulary')
                values=x[c].to_numpy()
                z.extend((values==v).astype(float) for v in vocab)
            A=np.column_stack(z)
            check(np.allclose(A[train].mean(0),m['mean'],atol=1e-10,rtol=1e-10),'scale center')
            std=A[train].std(0)
            check(np.allclose(np.where(std<1e-12,1,std),m['scale'],atol=1e-10,rtol=1e-10),'scale')
            q=expit(((A[test]-m['mean'])/m['scale'])@m['coef']+m['intercept'])
            err=error(q,prob[test])
            check(same(q>=m['threshold'],pred[test]),'calls')
            audits.append(dict(context=t,arm=a,outer=k,rows=int(test.sum()),n_features=len(m['raw']),
                               n_encoded=m['feature_count'],C=m['C'],threshold=m['threshold'],prob_error=err,
                               rank_error=rank_err,draw_error=draw_err,sklearn_error=r['sklearn_max_error']))
    return audits

def analyze():
    audit=pd.DataFrame(sum(pool(check_models,CONTEXTS),[]))
    check(audit.groupby('arm').rows.sum().eq(79135).all(),'rows')
    audit.to_csv(DEST/'verification.csv',index=False)
    observed=[]
    results={}
    for a in [*old,*new]:
        data=[]
        for t in CONTEXTS:
            root=(OUT if a in old else DEST)/t/a
            z=read(root/'result.json')
            data.append(np.vstack([[z[m] for m in metrics],np.load(root/'bootstrap.npy')]))
        tensor=np.stack(data)
        check(tensor.shape==(5,NS+1,4),'metric shape')
        results[a]=np.concatenate((tensor,tensor.mean(axis=0,keepdims=True)))
        for t,s in zip(contexts,results[a]):
            observed.append(dict(context=t,arm=a,**dict(zip(metrics,s[0]))))
    pd.DataFrame(observed).to_csv(DEST/'metrics.csv',index=False)
    diffs=np.stack([results[a]-results[b] for a,b in tests.values()])
    mean_auc=diffs[:,-1,:,0]
    radius=np.quantile(np.max(np.abs(mean_auc[:,1:]-mean_auc[:,:1]),axis=0),.95)
    # Compare computing contrasts before and after averaging, including all paired draws.
    for i,(a,b) in enumerate(tests.values()):
        error(diffs[i,:5].mean(axis=0),diffs[i,-1])
    for i,j in [(0,6),(2,4)]:
        error(diffs[i]+diffs[j],results['competition']-results['full'])
    rows=[]
    for i,(key,(a,b)) in enumerate(tests.items()):
        for t,x in zip(contexts,diffs[i]):
            lower,upper=np.percentile(x[1:],[2.5,97.5],axis=0)
            for j,m in enumerate(metrics):
                d=x[0,j]
                row=dict(test=key,description=names[i],arm=a,reference=b,context=t,metric=m,delta=d,lower=lower[j],upper=upper[j])
                if t=='mean' and j==0:
                    row.update(sim_lower=d-radius,sim_upper=d+radius)
                rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(DEST/'contrasts.csv',index=False)
    lookup=table.set_index(['test','context','metric'])
    def fmt(key,t,m):
        row=lookup.loc[key,t,m]
        low,high=(row.sim_lower,row.sim_upper) if t=='mean' and m=='auroc' else (row.lower,row.upper)
        return f'{100*row.delta:+.3f} ({100*low:+.3f} to {100*high:+.3f})'
    decision={key:bool((mean_auc[i:i+2,0]>radius).all()) for i,key in zip([0,2,4,6],['distance','count','distance_given_count','count_given_distance'])}
    summary=dict(statistical_support=decision,new_fold_fits=int((~audit.arm.isin(old)).sum()),shared_rows=int(audit[audit.arm=='full'].rows.sum()),
        simultaneous_radius=float(radius),max_errors=audit.filter(regex='_error$').max().to_dict())
    save(DEST/'summary.json',summary)
    text=['# Proximity to same-orientation Alus and number of intervening Alus','',
          '**Exploratory human development comparison · 2026-12-20**','',
          'All models include three network scores and the 34 annotations, including spacing. Distance denotes the nearest other same-orientation Alu for each arm plus the smaller and larger of those distances. Count includes Alus wholly between the arms in either orientation. The four distances represent two measurements.','',
          '## Mean changes across the five endpoints','',
          'Positive differences favor the added input. Differences are in percentage points. The AUROC intervals cover all eight mean contrasts simultaneously. F1 and endpoint intervals are ordinary paired 95% intervals.','',
          '| Contrast | AUROC change (95%) | F1 change (95%) |','|---|---:|---:|']
    for title,key in zip(names,tests):
        text.append(f"| {title} | {fmt(key,'mean','auroc')} | {fmt(key,'mean','f1')} |")
    text+=['','Each test below requires positive lower AUROC limits against both the reduced model and its matched shuffle. The same fitted stage and model selection procedure apply to all arms.','']
    for j,(label,key) in enumerate(zip(['Distances alone','Count alone','Distances after including count','Count after including distances'],decision)):
        conclusion='AUROC gain supported' if decision[key] else 'no clear AUROC gain'
        if (mean_auc[2*j:2*j+2,0]<-radius).all():
            conclusion='mean AUROC fell against both controls'
        text.append(f"- {label} — "+conclusion)
    text+=['','This analysis follows an observed gain for the joint model on the same development data. The comparisons measure predictive information. They cannot establish competition for RNA pairing.','',
           '## Changes by endpoint','']
    for t in CONTEXTS:
        text+=['### '+t,'','| Contrast | AUROC change (95%) | F1 change (95%) |','|---|---:|---:|']
        for title,key in zip(names,tests):
            text.append(f"| {title} | {fmt(key,t,'auroc')} | {fmt(key,t,'f1')} |")
        text.append('')
    text+=['## Checks','',f"Replayed the saved estimates and bootstrap arrays for both references. Verified the donor and target-arm assignments for each fold. Reconstructed predictions from saved coefficients, and checked AUROC by ranks and F1 by counts, including a replicated-row bootstrap draw. Each variant covered {summary['shared_rows']:,} rows. The largest discrepancy across checks was {max(summary['max_errors'].values()):.2g}. The source labels and network scores were shared across checks.",'',
           '[Script and inputs](../README.md) · [Scores](metrics.csv) · [Intervals](contrasts.csv) · [Verification](verification.csv)']
    (DEST/'RESULT.md').write_text('\n'.join(text)+'\n')
    for name,h in read(DEST/'inputs.json').items():
        check(sha256(Path(name))==h,'input changed',name)
    save(DEST/'scripts.json',{str(p):sha256(p) for p in [DIR/'split.py',DIR/'compare_split.py',HERE/'fit.py',HERE/'common.py',HERE/'metrics.c']})
    print('\n'.join(text[:25]),summary)

if __name__=='__main__':
    analyze()
