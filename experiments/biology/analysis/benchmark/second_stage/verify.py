"""Check saved OOF scores by rank sums and counts and replay saved transformations directly."""
from common import *
from scipy.stats import rankdata
from scipy.special import expit
import platform, sklearn, scipy, subprocess

def independent(y,p,call):
    pos=y.sum()
    auc=(rankdata(p)[y==1].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos))
    f1=2*np.sum((y==1)&(call==1))/(pos+call.sum())
    return np.array([auc,f1])

def verify_endpoint(t):
    folder=OUT/t
    x=pd.read_parquet(folder/'features.parquet')
    frames=[pd.read_parquet(folder/f'base_{k}.parquet') for k in FOLDS]
    draws=dict(np.load(OUT/'draws.npz'))
    ix=np.searchsorted(draws['ids'],x.pair_id)
    indices=np.repeat(np.arange(len(ix)),draws['weights'][854,ix])
    cfg=read(OUT/'features.json')
    detail=[]
    armsets={}
    for arm in pd.read_csv(OUT/'metrics.csv').arm.unique():
        loc=folder/arm
        models=read(loc/'models.json')
        r=read(loc/'result.json')
        d=pd.read_parquet(loc/'oof.parquet')
        boot=np.load(loc/'bootstrap.npy')
        check(d[ID].equals(x[ID]),t,arm,'keys')
        y,p,call=[d[c].to_numpy() for c in ('label','probability','prediction')]
        rank_err=error(independent(y,p,call),[r['auroc'],r['f1']])
        draw_err=error(independent(y[indices],p[indices],call[indices]),boot[854,:2])
        check((p>=d.threshold).eq(call).all(),'calls')
        check(len(models)==5 and all(m['raw']==models[0]['raw'] for m in models),'models')
        armsets[arm]=set(models[0]['raw'])
        for k,m in enumerate(models):
            base=frames[k]
            train=~x.development_fold.isin([k,(k+1)%5])
            test=x.development_fold==k
            check(m['outer_fold']==k and m['inner_fold']==(k+1)%5 and m['train_rows']==train.sum(),t,k)
            numerical=[c for c in m['raw'] if c not in m['vocabulary']]
            cols=[(base[c] if c in base else x[c]).to_numpy(dtype=float) for c in numerical]
            for c,v in m['vocabulary'].items():
                check(sorted(x.loc[train,c].unique())==v,t,arm,k,c,'vocab')
                vals=x[c].to_numpy()
                cols.extend((vals==v_i).astype(float) for v_i in v)
            mat=np.column_stack(cols)
            # Compare scaler statistics fitted on training folds only, allowing roundoff in long sums.
            check(np.allclose(mat[train].mean(0),m['mean'],rtol=1e-10,atol=1e-11),arm,'training means')
            std=mat[train].std(0)
            check(np.allclose(np.where(std<1e-12,1,std),m['scale'],rtol=1e-10,atol=1e-11),arm,'training scale')
            reconstructed=expit(((mat[test]-m['mean'])/m['scale'])@m['coef']+m['intercept'])
            delta=error(reconstructed,p[test])
            check((d.threshold[test]==m['threshold']).all(),'threshold')
            detail.append(dict(context=t,arm=arm,fold=k,n_train=m['train_rows'],n_outer=int(test.sum()),n_inner=int((~train&~test).sum()),
                               raw=len(m['raw']),encoded=m['feature_count'],C=m['C'],threshold=m['threshold'],inner_f1=m['inner_f1'],
                               rank_error=rank_err,draw_error=draw_err,probability_error=delta,sklearn_error=r['sklearn_max_error']))
    check(armsets['full']==set(cfg['full'])-{GAP}|{'gap','real_picture','graph_logit','cnn_logit'},'full features')
    for fam,cols in cfg['families'].items():
        check(armsets['omit_'+fam]==armsets['full']-{'gap' if c==GAP else c for c in cols},fam)
    for arm in ['duplex','window','full','competition']:
        for k in FOLDS:
            sizes=[v['encoded'] for v in detail if v['fold']==k and v['arm'] in [arm,arm+'_shuffled']]
            check(len(sizes)==2 and sizes[0]==sizes[1],arm,t,k,sizes)
    return detail

def verify_intervals():
    # Form all contrasts from separately stored arm estimates. Validate the two
    # simultaneous families by an independent direct calculation of deviations.
    table=pd.read_csv(OUT/'contrasts.csv')
    obs=pd.read_csv(OUT/'metrics.csv')
    draws={}
    for arm in obs.arm.unique():
        draws[arm]=np.stack([np.load(OUT/t/arm/'bootstrap.npy') for t in CONTEXTS])
        for i,metric in enumerate(['auroc','f1','auprc','brier']):
            values=obs.loc[obs.arm.eq(arm)].set_index('context')[metric]
            error([values.loc[list(CONTEXTS)].mean()],[values['mean']])
    for name in ['primary','removals']:
        rows=table[(table.comparison==name)&(table.context=='mean')&(table.metric=='auroc')]
        check(len(rows)==(6 if name=='primary' else 29),name)
        worst=np.zeros(NS)
        for r in rows.itertuples():
            delta=(draws[r.arm][:,:,0]-draws[r.reference][:,:,0]).mean(axis=0)
            error(np.percentile(delta,[2.5,97.5]),[r.lower,r.upper])
            worst=np.maximum(worst,np.abs(delta-r.delta))
        rad=np.percentile(worst,95)
        error(rows.delta-rad,rows.sim_lower)
        error(rows.delta+rad,rows.sim_upper)
    points=obs.set_index(['arm','context'])
    for r in table.itertuples():
        error([points.loc[(r.arm,r.context),r.metric]-points.loc[(r.reference,r.context),r.metric]],[r.delta])
    return len(table)

def score_inventory():
    import pyarrow.parquet as pq
    rows=[]
    for t in CONTEXTS:
        files=read(OUT/t/'input_hashes.json')
        for path,h in files.items():
            p=Path(path)
            if p==MASTER or p.suffix!='.parquet':
                continue
            meta=pq.ParquetFile(p)
            if 'picture_scores' in p.parts:
                cols=ID+[f'slot_{i}' for i in cr.SLOTS]
                producer='combined/score_combined.py:108' if t=='Combined' else 'score_tissues.py:150'
                rows_expected=SIZE[t][0]
            elif 'scores' in p.parts:
                cols=['example_id','outer_fold','graph_probability','cnn_probability']
                producer='gap_stage.py:score_run'
                rows_expected=SIZE[t][0]*5
            else:
                picture='fits' in p.parts
                cols=ID+['probability','prediction','threshold']+(['arm'] if picture else [])
                producer='fit_tissues.py:fit_context' if picture else 'PNAS step11 seed curve, all_runs/predictor'
                rows_expected=SIZE[t][0]*(3 if picture else 1)
            check(meta.metadata.num_rows==rows_expected and set(cols)<=set(meta.schema.names),p)
            rows.append(dict(context=t,path=path,source=producer,rows=rows_expected,fields=','.join(cols),
                             population='canonical development train/valid',sha256=h))
    check(len(rows)==60,'source count',len(rows))
    pd.DataFrame(rows).to_csv(OUT/'score_sources.csv',index=False)

def manifest():
    score_inventory()
    src=PNAS/'src/adarpro'
    scripts=[*HERE.glob('*.py'),HERE/'metrics.c',PIC/'fit_tissues.py',PIC/'check_reuse.py',
             src/'features/genomic_context.py',
             *[src/'models'/k for k in ['gap_stage.py','hierarchical_gate.py','multitask_oof.py','fixed_checkpoint_ensemble.py','residual.py']]]
    hashes=read(OUT/'inputs.json')
    for t in CONTEXTS:
        hashes.update(read(OUT/t/'input_hashes.json'))
    for p,h in hashes.items():
        check(sha256(Path(p))==h,p,'source changed')
    save(OUT/'manifest.json',dict(inputs=hashes,scripts={str(p):sha256(p) for p in scripts},
          python=sys.version,compiler=subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],
          platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,pandas=pd.__version__,
          pyarrow=pa.__version__,pnas_commit=subprocess.check_output(['git','-C',str(PNAS),'rev-parse','HEAD'],text=True).strip(),
          seeds=PNAS_SEEDS,permutation_seed=20261119,bootstrap_seed=20264821,paired_draws=NS,scope='train/valid development only'))

if __name__=='__main__':
    manifest()
    df=pd.DataFrame(sum(pool(verify_endpoint,CONTEXTS),[]))
    check(len(df)==650 and df.groupby('arm').n_outer.sum().eq(79135).all(),'fit count')
    df.to_csv(OUT/'fold_audit.csv',index=False)
    r=dict(fits=len(df),endpoints=df.context.nunique(),arms=df.arm.nunique(),rows_per_arm=df.n_outer.sum()//df.arm.nunique(),
           contrast_rows=verify_intervals(),max_errors=df.filter(regex='_error$').max().to_dict(),
           full_dimensions=df[df.arm=='full'].encoded.agg(['min','max']).to_dict())
    save(OUT/'verification.json',r)
    print(r)
