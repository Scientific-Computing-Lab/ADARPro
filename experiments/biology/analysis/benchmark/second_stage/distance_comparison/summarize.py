"""Equal-weight paired gain and retained fraction. Brier differences are reductions."""
from distance import *
from sklearn.metrics import roc_auc_score
metrics=fit.METRICS+['within_auc','across_auc']
labels={'A':'Three network scores','S':'Scores + spacing','B':'Scores + both distance types','C':'B + 33 other annotations'}
def interval(a):
    return tuple(float(v) for v in (a[0],*np.percentile(a[1:],[2.5,97.5])))
def fmt(a,f=100,d=3):
    v,l,u=interval(a)
    return f'{v*f:+.{d}f} ({l*f:+.{d}f} to {u*f:+.{d}f})'
def ratio(num,den):
    if interval(den)[1]<=0: return None
    if (den==0).any(): return None
    return num/den
def summarize():
    for k,h in read(dest/'pins.json').items():
        check(sha256(Path(k))==h,k)
    audit=pd.concat([pd.read_csv(dest/t/'checks.csv') for t in CONTEXTS],ignore_index=True)
    check(audit.groupby('stage').rows.sum().eq(79135).all(),'rows')
    audit.to_csv(dest/'checks.csv',index=False)
    data={t:dict(np.load(dest/t/'metrics.npz')) for t in CONTEXTS}
    data['mean']={k:np.mean([data[t][k] for t in CONTEXTS],axis=0) for k in cols}
    # Independent check of within- and across-duplex comparison counts using
    # binary searches for lower and tied negative predictions, for every stage.
    err=0
    def wins(p):
        a=p.probability[p.label==1].to_numpy()
        b=np.sort(p.probability[p.label==0].to_numpy())
        return np.array([(np.searchsorted(b,a,'left').sum()+np.searchsorted(b,a,'right').sum())/2,len(a)*len(b)])
    for t in CONTEXTS:
        for k in cols:
            base=dest/t if k=='B' else (split if k=='C' else OUT)/t/keys[k]
            p=pd.read_parquet(base/'oof.parquet')
            inner=sum(wins(g) for _,g in p.groupby('pair_id'))
            outer=wins(p)-inner
            err=max(err,error([inner[0]/inner[1],outer[0]/outer[1]],data[t][k][0,4:]))
    absolute=[];differences=[];shares=[];summary=[]
    for t,z in data.items():
        for k,v in z.items():
            absolute.append(dict(endpoint=t,stage=k,name=labels[k],**dict(zip(metrics,v[0]))))
        for j,m in enumerate(metrics):
            a,s,b,c=[z[k][:,j]*(-1 if m=='brier' else 1) for k in 'ASBC']
            contrasts={'spacing':s-a,'both_distances':b-a,'neighbor_after_spacing':b-s,
                       'other_annotations':c-b,'total':c-a,'above_90_percent':(b-a)-.90*(c-a)}
            error((b-a)+(c-b),c-a)
            for key,v in contrasts.items():
                value,lo,hi=interval(v)
                differences.append(dict(endpoint=t,metric=m,contrast=key,change=value,lower=lo,upper=hi))
            share=ratio(b-a,c-a)
            if share is None:
                txt='unstable denominator'
            else:
                v,l,h=interval(share*100)
                ov,ol,oh=interval((1-share)*100)
                shares.append(dict(endpoint=t,metric=m,retained=v,lower=l,upper=h,other_share=ov,other_lower=ol,other_upper=oh,
                                   nonpositive_denominator_draws=int(np.sum(c[1:]<=a[1:]))))
                txt=f'{v:.1f}% ({l:.1f} to {h:.1f}%)'
            if m in ['auroc','f1']:
                summary.append(f'| {t} | {m.upper()} | {fmt(b-a)} | {fmt(c-b)} | {fmt(c-a)} | {txt} |')
    pd.DataFrame(absolute).to_csv(dest/'metrics.csv',index=False)
    diff=pd.DataFrame(differences)
    diff.to_csv(dest/'contrasts.csv',index=False)
    pd.DataFrame(shares).to_csv(dest/'retained_percent.csv',index=False)
    info=dict(n_fits=sum(len(read(dest/t/'models.json')) for t in CONTEXTS),rows=int(audit.query("stage=='B'").rows.sum()),
              max_ranking_partition_error=err,max_errors=audit.filter(regex='error').max().to_dict(),bootstrap=NS,
              scripts={p.name:sha256(p) for p in [DIR/'distance.py',DIR/'summarize.py']})
    save(dest/'verified.json',info)
    lines=['# How much improvement do the two kinds of distance retain?','',
           '**Human development data · 2026-12-20**','',
           'All four logistic models receive the same three network scores. The picture CNN itself also uses spacing. This comparison measures the gain from giving annotations directly to the logistic stage. No model here isolates the total role of spacing in the networks. The intervening repeat count is excluded throughout.','',
           '## Mean performance across the five endpoints','',
           '| Stage | Logistic inputs | AUROC | F1 | Brier | Within duplex AUROC | Across duplexes AUROC |','|---|---|---:|---:|---:|---:|---:|']
    for k in 'ASBC':
        vals=data['mean'][k][0]
        lines.append(f'| {k} | {labels[k]} | '+' | '.join(f'{vals[j]:.5f}' for j in [0,1,3,4,5])+' |')
    lines+=['','## Improvement in percentage points with paired 95% intervals','',
            'The first change compares B with A. The second compares C with B. The total compares C with A. The retained percentage divides the first change by the total for each draw. The overall percentage uses the ratio of equal-weight mean changes. Intervals for the ratios are omitted when the interval for the total gain includes zero. Fractions describe performance retained after refitting. They do not allocate shared biological effects.','',
            '| Endpoint | Metric | Both distance types | Remaining 33 | Total | Retained share |','|---|---|---:|---:|---:|---:|',*summary,'',
            '## Incremental gains and the 90% example','',
            'Positive values favor the added inputs. In the last column a negative value indicates that B retained less than 90% of the gain from A to C. AUROC and F1 changes are in percentage points. Brier changes are reductions in mean squared probability error in original units.','',
            '| Mean metric | Spacing alone | Neighbors after spacing | Both distance types | Remaining 33 | Distance gain minus 90% of total |','|---|---:|---:|---:|---:|---:|']
    for j,m in enumerate(metrics):
        a,s,b,c=[data['mean'][k][:,j]*(-1 if m=='brier' else 1) for k in 'ASBC']
        lines.append('| '+m+' | '+' | '.join(fmt(v,1,6) if m=='brier' else fmt(v) for v in [s-a,b-s,b-a,c-b,b-a-.9*(c-a)])+' |')
    lines+=['','AUROC measures how often a high-editing site outranks a low-editing site, giving half credit to ties. F1 summarizes precision and recall at the inner-fold threshold. Within and across duplexes refer to comparisons of sites with the same or different duplex IDs, giving each eligible comparison equal weight. Each bootstrap draw preserves the original IDs even when a duplex is sampled repeatedly.','',
            f"Verified {info['n_fits']} new fold fits on {info['rows']:,} rows and replayed the saved reference probabilities and all bootstrap arrays. The estimates use {NS:,} common draws of whole duplexes across all endpoints, including Combined. They condition on the fitted models. The analysis is exploratory on previously examined development rows.",'',
            '[Protocol and scripts](../README.md) · [Metrics](metrics.csv) · [Contrasts](contrasts.csv) · [Percentages](retained_percent.csv) · [Checks](verified.json)']
    (dest/'RESULT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':
    summarize()
