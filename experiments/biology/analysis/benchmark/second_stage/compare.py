"""Paired endpoint intervals and simultaneous mean AUROC comparisons. No fitting."""
from common import *
from itertools import combinations
METRICS=['auroc','f1','auprc','brier']
CAND=['duplex','window','full']
GAP_DROP='omit_I1_genomic_gap'
cfg=read(OUT/'features.json')
phase=sys.argv[1]
points={}
data={}
def collect(arm):
    if arm in data: return data[arm]
    ds=[]
    for t in CONTEXTS:
        root=OUT/t/arm
        r=read(root/'result.json')
        check((r['n'],r['pairs'])==SIZE[t] and t==r['context'] and r['arm']==arm,t,arm)
        v=np.load(root/'bootstrap.npy')
        check(v.shape==(NS,4),t,arm)
        ds.append(np.vstack([[r[k] for k in METRICS],v]))
    vals=np.stack(ds)
    data[arm]=np.concatenate([vals,vals.mean(0,keepdims=True)])
    for t,d in zip([*CONTEXTS,'mean'],data[arm]):
        points[(arm,t)]=dict(arm=arm,context=t,raw_inputs=r['inputs'],**dict(zip(METRICS,d[0])))
    return data[arm]
rows=[]
def contrasts(label,tests,sim=False):
    diffs=np.stack([collect(a)-collect(b) for a,b in tests])
    # last endpoint = equal-weight mean. Center each contrast on its own observed difference.
    if sim:
        centered=diffs[:,-1,1:,0]-diffs[:,-1,:1,0]
        radius=float(np.quantile(np.max(abs(centered),axis=0),.95))
    for (a,b),diff in zip(tests,diffs):
        for t,x in zip([*CONTEXTS,'mean'],diff):
            lo,hi=np.quantile(x[1:],[.025,.975],axis=0)
            for j,m in enumerate(METRICS):
                delta=x[0,j]
                row=dict(comparison=label,arm=a,reference=b,context=t,metric=m,delta=delta,lower=lo[j],upper=hi[j])
                if sim and t=='mean' and m=='auroc':
                    row.update(sim_lower=delta-radius,sim_upper=delta+radius)
                rows.append(row)

contrasts('primary',[(k,ref) for k in CAND for ref in ('picture',k+'_shuffled')],True)
contrasts('width',[(b,a) for a,b in combinations(CAND,2)])
contrasts('spacing_first',[('picture','scores')])
contrasts('picture_check',[('picture','baseline')])
tab=pd.DataFrame(rows)
p=tab.query("comparison=='primary' and context=='mean' and metric=='auroc'")
ok=[c for c in CAND if (p[p.arm==c].sim_lower>0).all()]
warn=tab.query("comparison=='primary' and context!='mean' and metric=='f1' and upper<0")
review=sorted(set(warn.arm)&set(ok))
eligible=[k for k in ok if k not in review]
carry=eligible[0] if eligible else 'picture'
for k in eligible[1:]:
    test=tab.query("comparison=='width' and metric=='auroc' and context=='mean' and arm==@k and reference==@carry")
    if test.lower.item()>0:
        carry=k
decision=dict(qualify=ok,f1_review=review,carry=carry)
print(p[['arm','reference','delta','sim_lower','sim_upper']].to_string(index=False))
print(decision)
if phase=='primary':
    save(OUT/'decision.json',decision)
    tab.to_csv(OUT/'primary.csv',index=False)
else:
    check(decision==read(OUT/'decision.json'),'decision')
    contrasts('competition',[('competition',carry),('competition','competition_shuffled')])
    families=['omit_'+k for k in cfg['families']]
    contrasts('removals',[('full',k) for k in families]+[(k,GAP_DROP) for k in families if k!=GAP_DROP],True)
    tab=pd.DataFrame(rows)
    rem=tab.query("comparison=='removals' and metric=='auroc' and context=='mean'")
    ranked=rem[rem.arm=='full'].sort_values('delta',ascending=False).copy()
    ranked['family']=ranked.reference.str.removeprefix('omit_')
    ranked['rank']=np.arange(1,len(ranked)+1)
    diff=rem[rem.arm!='full'].set_index('arm')
    for c in ['delta','sim_lower','sim_upper']:
        ranked['gap_minus_family_'+c]=ranked.reference.map(diff[c])
    f1=tab.query("comparison=='removals' and metric=='f1' and context=='mean' and arm=='full'").set_index('reference')
    for c in ['delta','lower','upper']: ranked['f1_'+c]=ranked.reference.map(f1[c])
    ranked.to_csv(OUT/'family_ranking.csv',index=False)
    print(ranked[['family','delta','sim_lower','sim_upper','gap_minus_family_sim_lower','f1_delta']].to_string(index=False))
    save(OUT/'spacing.json',dict(rank=int(ranked[ranked.reference==GAP_DROP]['rank'].item()),
        largest_confirmed=bool((rem[rem.reference==GAP_DROP].sim_lower>0).all()),families=len(ranked),
        lower_than_spacing=int((diff.sim_lower>0).sum()),unresolved=diff.index[(diff.sim_lower<=0)&(diff.sim_upper>=0)].tolist()))
    print(read(OUT/'spacing.json'))
    tab.to_csv(OUT/'contrasts.csv',index=False)
    print(tab.query("comparison in ['competition','spacing_first'] and context=='mean'").to_string(index=False))
    means=pd.DataFrame(list(points.values()))
    means.to_csv(OUT/'metrics.csv',index=False)
    print(means.query("context=='mean' and not arm.str.startswith('omit_')").to_string(index=False))
