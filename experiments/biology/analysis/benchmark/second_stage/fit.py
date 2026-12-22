"""Second-stage ablations only. Every outer fold uses the matching network scores for all roles."""
from common import *
import ctypes as ct, argparse, tempfile, subprocess
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss
from scipy.special import expit
import fit_tissues as ft
from fit_tissues import gap

METRICS=['auroc','f1','auprc','brier']
SCORES=['graph_logit','cnn_logit','real_picture']
BASE=gap.ARMS['gap']+['real_picture']
CAND=['duplex','window','full']
GAP_DROP='omit_I1_genomic_gap'

def bootstrap(pred,bank):
    # Row zero evaluates all observed rows once. Remaining rows are paired resamples.
    ids=bank['ids']
    wt=np.vstack([np.ones(len(ids),dtype=np.int32),bank['weights']])
    o=pred.sort_values('probability',ascending=False,kind='stable')
    ki=np.searchsorted(ids,o.pair_id)
    check(same(ids[ki],o.pair_id),'duplex keys')
    p=o.probability.to_numpy()
    check(np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'probability')
    y=o.label.to_numpy()
    call=o.prediction.to_numpy()
    end=np.r_[p[1:]!=p[:-1],True]
    out=np.empty((len(wt),4),dtype=np.float64)
    arr=[np.ascontiguousarray(a,dtype=np.int32) for a in (wt,ki,y,call,end)]
    err=np.ascontiguousarray((p-y)**2,dtype=np.float64)
    evaluate(len(p),len(wt),len(ids),*[ct.c_void_p(a.ctypes.data) for a in arr+[err,out]])
    check(np.isfinite(out).all() and out.min()>=0 and out.max()<=1+1e-12,'metrics')
    dev=0
    for i in (0,1,37,NS):
        w=wt[i,ki]
        ref=[roc_auc_score(y,p,sample_weight=w),f1_score(y,call,sample_weight=w),
             average_precision_score(y,p,sample_weight=w),brier_score_loss(y,p,sample_weight=w)]
        dev=max(dev,error(out[i],ref))
    return out,dev

def specifications(cfg):
    groups={'duplex':DUP,'window':cfg['window'],'full':[c for c in cfg['full'] if c!=GAP]}
    specs={'baseline':gap.ARMS['gap'],'picture':BASE,'scores':SCORES}
    for k,extra in groups.items():
        specs[k]=BASE+extra
        specs[k+'_shuffled']=BASE+['sh_'+c for c in extra]
    for fam,omit in cfg['families'].items():
        excluded=['gap' if c==GAP else c for c in omit]
        specs['omit_'+fam]=[c for c in specs['full'] if c not in excluded]
        check(len(specs['omit_'+fam])==37-len(omit),fam)
    if (OUT/'decision.json').exists():
        ref=read(OUT/'decision.json')['carry']
        specs['competition']=specs[ref]+COMP
        specs['competition_shuffled']=specs[ref]+['sh_'+c for c in COMP]
    return specs

def fit_one(t,k,base,features,raw,cfg):
    train=~base.development_fold.isin([k,(k+1)%5])
    cat=[c for c in raw if c.removeprefix('sh_') in cfg['categorical']]
    num=[c for c in raw if c not in cat]
    extra=[c for c in num if c not in base]
    table=pd.concat([base,features[extra].astype(float)],axis=1)
    columns=num.copy()
    categories={}
    unknown={}
    if cat:
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=float)
        enc.fit(features.loc[train,cat])
        names=list(enc.get_feature_names_out(cat))
        encoded=enc.transform(features[cat])
        table=pd.concat([table,pd.DataFrame(encoded,columns=names)],axis=1)
        columns+=names
        categories=dict(zip(cat,enc.categories_))
        unknown={c:int((~features[c].isin(categories[c])).sum()) for c in cat}
    check(len(columns)==len(set(columns)) and not set(ID)&set(columns),'columns')
    pred,sel,model=gap.fit_arm_model(table,columns,k,PNAS_SEEDS[0])
    scale=model[0]
    z=(pred[columns].to_numpy()-scale.mean_)/scale.scale_
    err=error(expit(z@model[-1].coef_[0]+model[-1].intercept_[0]),pred.probability)
    check(same(pred.prediction,pred.probability>=pred.threshold),'threshold')
    params={**sel,'raw':raw,'names':columns,'vocabulary':categories,'unknown':unknown,'mean':scale.mean_,
            'scale':scale.scale_,'coef':model[-1].coef_[0],'niter':int(model[-1].n_iter_[0]),'reconstruction_error':err}
    return pred[ID+['probability','prediction','threshold']],params

def endpoint(arg):
    t,arms=arg
    root=OUT/t
    cfg=read(OUT/'features.json')
    specs=specifications(cfg)
    x=pd.read_parquet(root/'features.parquet')
    bases=[pd.read_parquet(root/f'base_{k}.parquet') for k in FOLDS]
    for k,base in enumerate(bases):
        check(all(same(x[c],base[c]) for c in ID),t,k,'identities')
        error(base.gap,x[GAP])
        roles=np.select([base.development_fold==k,base.development_fold==(k+1)%5],[1,2],default=0)
        check(len(np.unique(roles))==3 and base.groupby('pair_id').development_fold.nunique().eq(1).all(),'split')
    bank=dict(np.load(OUT/'draws.npz'))
    for arm in arms:
        start=time.monotonic()
        dest=root/arm
        dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():
            raise FileExistsError(dest)
        folds,models=zip(*[fit_one(t,k,b,x,specs[arm],cfg) for k,b in enumerate(bases)])
        pred=align(pd.concat(folds),x.example_id)
        check(all(same(x[c],pred[c]) for c in ID),t,arm,'pooled')
        if arm in ('baseline','picture'):
            prev=pd.read_parquet(inputs(t)/'fits'/t/'oof_predictions.parquet')
            ft.check_reference(pred,prev[prev.arm==('baseline' if arm=='baseline' else 'real_picture')])
        fitted=time.monotonic()
        boot,dev=bootstrap(pred,bank)
        pred.to_parquet(dest/'oof.parquet',index=False)
        save(dest/'models.json',models)
        np.save(dest/'bootstrap.npy',boot[1:])
        row=dict(context=t,arm=arm,n=len(pred),pairs=pred.pair_id.nunique(),inputs=len(specs[arm]),
                 dimensions=[m['feature_count'] for m in models],fit_seconds=fitted-start,
                 interval_seconds=time.monotonic()-fitted,sklearn_max_error=dev,**dict(zip(METRICS,boot[0])))
        save(dest/'result.json',row)
        print(t,arm,round(time.monotonic()-start,2),'s',flush=True)
    return t

def run(phase):
    global evaluate
    replay=pd.read_csv(OUT/'replay.csv')
    check(len(replay)==5 and replay[['baseline','picture']].max().max()<=1e-9 and read(OUT/'parity.json')['rows']==79135,'preflight')
    cfg=read(OUT/'features.json')
    phases={'pilot':['baseline','picture','duplex','duplex_shuffled'],
            'wider':['scores','window','window_shuffled','full','full_shuffled'],
            'reduced':[GAP_DROP],
            'removals':['omit_'+k for k in cfg['families'] if 'omit_'+k!=GAP_DROP],
            'competition':['competition','competition_shuffled']}
    arms=phases[phase]
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        so=Path(tmp)/'metrics.so'
        subprocess.run(['gcc','-Wall','-Werror','-O3','-shared','-fPIC',str(HERE/'metrics.c'),'-o',str(so)],check=True)
        evaluate=ct.CDLL(str(so)).evaluate
        evaluate.restype=None
        evaluate.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
        pool(endpoint,[(t,arms) for t in CONTEXTS])
    save(OUT/f'time_{phase}.json',dict(phase=phase,seconds=time.monotonic()-start,arms=arms))
if __name__=='__main__':
    run(sys.argv[1])
