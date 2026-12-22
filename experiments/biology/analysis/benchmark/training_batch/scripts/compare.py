"""A long, B unchanged long weights on windows, C matched window retraining."""
from stages import *
from multiprocessing import Pool
root=B/'models/length'
reuse=B/'models/long_on_windows'
contrasts=[('B','A'),('C','B'),('C','A')]
def long_window(x,t,kind,k):
    receipts=read(reuse/'complete.json')['receipts']
    check(len(receipts)==50,'long window coverage')
    values=[]
    for seed in spec['graph_local_seeds']:
        d=reuse/f'{t}_{kind}_{seed}'
        pin(d/'done.json',receipts[d.name])
        f=d/f'fold_{k}.parquet'
        pin(f,read(d/'done.json')[f.name])
        values.append(aligned(x,pd.read_parquet(f),ID).probability.to_numpy())
    return fit.gap.logit(fit.gap.average_probabilities(values))
def inputs(t):
    path=IN/f'{t}_canonical.parquet'
    pin(path,read(IN/'geometry.json')['files'][path.name])
    x=pd.read_parquet(path,columns=ID+['site_index'])
    info=read(IN/'shared.json')
    check(info['features']==shared[3:],'shared fields')
    path=IN/'shared.parquet'
    pin(path,info['sha256'])
    g=pd.read_parquet(path).set_index('site_index',verify_integrity=True).loc[x.site_index]
    return pd.concat([x[ID],g.reset_index(drop=True)],axis=1)
def build(x,t,k):
    a,b,c=(x.copy() for _ in range(3))
    f=S/'run'/t/f'base_{k}.parquet'
    pin(f,read(S/'competition_split/run/inputs.json')[str(f)])
    full=aligned(x,pd.read_parquet(f))
    for kind,short in [('graph','short_graph'),('cnn','short_local')]:
        col=kind+'_logit'
        a[col]=full[col]
        b[col]=long_window(x,t,kind,k)
        c[col],_=average_jobs(x,t,short,k)
    a['real_picture'],slots=average_jobs(x,t,'long_picture_no_gap',k)
    b['real_picture'],same=average_jobs(x,t,'long_picture_no_gap',k,'window_probability')
    check(slots==same,'A and B weights')
    c['real_picture'],_=average_jobs(x,t,'short_picture_no_gap',k)
    return {'A':a,'B':b,'C':c}
def fold(k,frames):
    x=frames['A']
    sel=x.development_fold.eq((k+1)%5).to_numpy()
    outer=x.development_fold.eq(k).to_numpy()
    train=~(sel|outer)
    check(not set(x.loc[outer,'pair_id'])&set(x.loc[~outer,'pair_id']),'outer overlap')
    models={}; calls={}
    for arm,d in frames.items():
        match(x,d,ID+shared[3:])
        check(set(d.columns)==set(ID+shared),'unexpected input')
        if arm=='B':
            source=models['A']
            p=frozen_apply(source,d)
            h,f=best_f1_threshold(d.label.to_numpy()[sel],p[sel])
            model=dict(source,threshold=float(h),selection_f1=float(f),weights_from='A')
        else:
            model,p=learn(d,shared,train,sel,20260821+k)
        models[arm]=dict(model,outer=k,inner=(k+1)%5)
        h=model['threshold']
        calls[arm]=d.loc[outer,ID+scores].assign(probability=p[outer],threshold=h,prediction=(p[outer]>=h).astype(int))
    return calls,models
def run(t):
    x=inputs(t)
    path=root/t
    path.mkdir(exist_ok=True)
    preds={a:[] for a in 'ABC'}
    params={a:[] for a in 'ABC'}
    for k in range(5):
        data=build(x,t,k)
        calls,models=fold(k,data)
        for arm,z in data.items():
            frame(path/f'{arm}_{k}_inputs.parquet',z)
            preds[arm].append(calls[arm])
            params[arm].append(models[arm])
    draws=bank()
    for a in 'ABC':
        p=aligned(x,pd.concat(preds[a]),ID)
        metrics(t,a,p,draws,path,params[a])
        for k,m in enumerate(read(path/a/'models.json')):
            d=pd.read_parquet(path/f'{a}_{k}_inputs.parquet')
            outer=d.development_fold.eq(k)
            y=frozen_apply(m,d[outer])
            check(np.max(np.abs(y-p.probability[outer]))<1e-12 and
                  np.array_equal(y>=m['threshold'],p.prediction[outer]),'OOF replay')
    save(path/'sources.json',{f.name:sha(f) for f in path.glob('*_inputs.parquet')})
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    with Pool(4) as pool:pool.map(run,T)
    summarize(root,'ABC',contrasts)
