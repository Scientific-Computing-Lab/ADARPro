"""Paired changes in percentage points. Single-step simultaneous limits on mean AUROC."""
from design import *
metric_names=['AUROC','F1','AUPRC','Brier','within','error_rate']
def summary():
    rows=[];changes=[];choices=[];checks=[]
    for t in CONTEXTS:
        for name,bank in [('changes',changes),('selection',choices),('checks',checks)]:
            bank.append(pd.read_csv(R/t/(name+'.csv')))
    checks=pd.concat(checks)
    check(len(checks)==50 and checks.max_error.max()<1e-12,'reconstruction')
    checks.to_csv(R/'checks.csv',index=False)
    m=pd.concat(changes)
    check((m.before-m.fixed+m.introduced==m.after).all(),'error counts')
    m.to_csv(R/'changes.csv',index=False)
    m.groupby(['scope','reference','arm','side'])[['before','fixed','introduced','after']].sum().reset_index().to_csv(R/'change_totals.csv',index=False)
    totals=m.query('reference=="B"').pivot(index=['scope','context','arm'],columns='side',values='after').reset_index()
    totals['errors']=totals.FN+totals.FP
    size=pd.read_csv(R/'coverage.csv').drop_duplicates('context').set_index('context')
    totals['rows']=np.where(totals.scope=='primary',totals.context.map(size.rows),totals.context.map(size.sensitivity_rows))
    pooled=totals.groupby(['scope','arm'])[['FN','FP','errors','rows']].sum().reset_index().assign(context='pooled observations')
    totals=pd.concat([totals,pooled],ignore_index=True)
    totals['rate']=totals.errors/totals.rows
    totals.to_csv(R/'error_counts.csv',index=False)
    freq=pd.concat(choices).groupby(['scope','model','family']).agg(times=('kept','sum'),mean_rank=('rank','mean')).reset_index()
    freq.sort_values(['scope','model','times'],ascending=[True,True,False]).to_csv(R/'selection.csv',index=False)
    tables=[]
    for scope in ['primary','sensitivity']:
        data={t:dict(np.load(R/t/f'{scope}_metrics.npz')) for t in CONTEXTS}
        keys=list(data[CONTEXTS[0]])
        check(all(set(u)==set(keys) for u in data.values()),'names')
        data['mean']={k:np.mean([v[k] for v in data.values()],axis=0) for k in keys}
        comparisons=[('reference','C','B')]
        for base_name in ['B','C']:
            for fam in ['all',*newfam]:
                n=base_name+'_'+fam
                comparisons+=[('addition',n,base_name),('addition',n,base_name+'_sh_'+fam)]
        comparisons.extend([('addition','selected','C'),('addition','selected','sh_selected'),('reference','selected','B')])
        if scope=='primary':
            comparisons.extend([('removal','C_all',n) for n in keys if n.startswith(('drop_','out_'))])
        for t,values in data.items():
            for k,v in values.items():
                rows.append(dict(scope=scope,context=t,model=k,**dict(zip(metric_names,v[0]))))
            for group in ['reference','addition','removal']:
                specs=[(a,b) for g,a,b in comparisons if g==group]
                if not specs:continue
                delta=np.stack([100*(values[a]-values[b]) for a,b in specs])
                quant=np.quantile(delta[:,1:,:],[.025,.975],axis=1)
                # Max centered absolute difference, separately for each metric.
                rad=np.quantile(np.max(abs(delta[:,1:,:]-delta[:,0:1,:]),axis=0),.95,axis=0)
                for j,(a,b) in enumerate(specs):
                    for h,metric in enumerate(metric_names):
                        mean=delta[j,0,h]
                        tables.append(dict(scope=scope,context=t,group=group,model=a,reference=b,metric=metric,pp=mean,lo=quant[0,j,h],hi=quant[1,j,h],
                                           sim_lo=mean-rad[h],sim_hi=mean+rad[h]))
    df=pd.DataFrame(tables)
    df.to_csv(R/'contrasts.csv',index=False)
    scores=pd.DataFrame(rows)
    scores.to_csv(R/'scores.csv',index=False)
    aligned=scores.merge(totals,left_on=['scope','context','model'],right_on=['scope','context','arm'],validate='one_to_one')
    check(len(aligned)==len(totals[totals.context!='pooled observations']),'counts')
    error(aligned.rate,aligned.error_rate)
    for scope in ['primary','sensitivity']:
        sub=df.query('scope==@scope and context=="mean"')
        for g in ['addition','removal']:
            z=sub.query('group==@g')
            if z.empty:continue
            tab=z.query('metric=="AUROC"').copy()
            for met in ['F1','within','error_rate']:
                tab[met]=z[z.metric==met].pp.to_numpy()
            tab=tab.sort_values('pp',ascending=False)
            tab.to_csv(R/f'{scope}_{g}.csv',index=False)
            print(scope,g,tab[['model','reference','pp','sim_lo','sim_hi','F1']].head(12).round(4).to_string(index=False))
    decision={}
    for n in ['C_all']+['C_'+f for f in newfam]+['selected']:
        tests=df.query('scope=="primary" and context=="mean" and group=="addition" and model==@n and metric=="AUROC"')
        check(len(tests)==2 and 'C' in tests.reference.values,n)
        decision[n]=bool((tests.sim_lo>0).all())
    save(R/'decision.json',decision)
    print('Cleared both simultaneous bounds',decision)
if __name__=='__main__':summary()
