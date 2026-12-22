"""Fit A and C on training only. B uses model A and a separate validation threshold."""
from stages import *
from sklearn.metrics import roc_auc_score
out=B/'models'
def inputs(t):
    path=IN/f'{t}_canonical.parquet'
    pin(path,read(IN/'geometry.json')['files'][path.name])
    x=pd.read_parquet(path,columns=ID+['site_index'])
    info=read(IN/'shared.json')
    check(info['features']==shared[3:] and len(shared)==27,'shared fields')
    path=IN/'shared.parquet'
    pin(path,info['sha256'])
    g=pd.read_parquet(path).set_index('site_index',verify_integrity=True).loc[x.site_index]
    return pd.concat([x[ID],g.reset_index(drop=True)],axis=1)
def base(t,x):
    meta=read(out/f'{t}_replay.json')
    f=out/f'{t}_base.parquet'
    pin(f,meta['sha256'])
    check(len(meta['checks'])==10 and all(r['max_abs']<=1e-5 and r['changes']==0 for r in meta['checks']),t)
    v=aligned(x,pd.read_parquet(f),ID)
    for kind in ('graph','cnn'):
        for suffix in ('','_window'):
            prefix=kind+suffix
            z=[v[f'{prefix}_{s}'].to_numpy() for s in spec['graph_local_seeds']]
            check(np.array_equal(fit.gap.logit(fit.gap.average_probabilities(z)),v[prefix+'_logit']),'base logits')
    return v
def build(t):
    x=inputs(t)
    v=base(t,x)
    a,b,c=(x.copy() for _ in range(3))
    slots={}
    for kind,arm in [('graph','short_graph'),('cnn','short_local')]:
        a[kind+'_logit']=v[kind+'_logit']
        b[kind+'_logit']=v[kind+'_window_logit']
        c[kind+'_logit'],slots[arm]=average_jobs(x,t,arm,'published')
    a['real_picture'],slots['long_picture_no_gap']=average_jobs(x,t,'long_picture_no_gap','published')
    b['real_picture'],same=average_jobs(x,t,'long_picture_no_gap','published','window_probability')
    check(same==slots['long_picture_no_gap'],'matched picture weights')
    c['real_picture'],slots['short_picture_no_gap']=average_jobs(x,t,'short_picture_no_gap','published')
    check(len(set(sum(slots.values(),[])))==20,'slot inventory')
    return {'A':a,'B':b,'C':c},slots
def export(t,frames,slots,path):
    x=frames['A']
    train=x.source_split.eq('train').to_numpy()
    valid=x.source_split.eq('valid').to_numpy()
    check(train.sum()==spec['endpoints'][t]['train'] and valid.sum()==spec['endpoints'][t]['valid'],t)
    y=x.label.to_numpy()[valid]
    params={};summary=[]
    for name,z in frames.items():
        match(x,z,ID+shared[3:])
        check(set(z.columns)==set(ID+shared) and not z.isna().any().any(),t)
        if name=='B':
            p=frozen_apply(params['A'],z)
            h,f=best_f1_threshold(y,p[valid])
            model=dict(params['A'],threshold=float(h),selection_f1=float(f))
        else:
            model,p=learn(z,shared,train,valid,spec['graph_local_seeds'][0])
        save(path/f'{name}.json',model)
        params[name]=read(path/f'{name}.json')
        h=params[name]['threshold']
        frame(path/f'{name}_inputs.parquet',z)
        frame(path/f'{name}_scores.parquet',z[ID].assign(probability=p,threshold=h,prediction=(p>=h).astype(int)))
        replay=frozen_apply(params[name],pd.read_parquet(path/f'{name}_inputs.parquet',columns=shared))
        calls=pd.read_parquet(path/f'{name}_scores.parquet')
        match(z,calls,ID)
        err=float(np.max(np.abs(replay-calls.probability)))
        check(err<1e-12 and np.array_equal(replay>=h,calls.prediction),'export replay')
        f1=float(f1_score(y,replay[valid]>=h))
        check(abs(params[name]['selection_f1']-f1)<1e-12,'f1')
        summary.append(dict(context=t,condition=name,validation_n=len(y),threshold=h,validation_f1=f1,
                            validation_auroc=float(roc_auc_score(y,p[valid])),replay_error=err))
    def weights(d):return {k:v for k,v in d.items() if k not in ('threshold','selection_f1')}
    check(weights(params['A'])==weights(params['B']),'A/B parameters')
    save(path/'complete.json',dict(slots=slots,selection_only=summary,
         hashes={p.name:sha(p) for p in path.iterdir() if p.name!='complete.json'}))
def run(t):
    frames,slots=build(t)
    path=out/t
    path.mkdir()
    export(t,frames,slots,path)
    print(t,'three exports verified',flush=True)
if __name__=='__main__':run(sys.argv[1])
