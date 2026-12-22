"""Fit on the published training partition and verify exported stages on validation."""
from stages import *
from sklearn.metrics import roc_auc_score
def annotate(t,x):
    f=S/'run'/t/'features.parquet'
    frozen(f)
    g=aligned(x,pd.read_parquet(f),ID)
    check(np.allclose(g.inv_genomic_gap_log1p,x.gap,rtol=0,atol=1e-6),'gap')
    return pd.concat([x,g[[c for c in core if c not in x]]],axis=1)
def export(t,x,out,slotlist):
    train=x.source_split.eq('train').to_numpy()
    valid=x.source_split.eq('valid').to_numpy()
    check(train.sum()==spec['endpoints'][t]['train'] and valid.sum()==spec['endpoints'][t]['valid'],t)
    forms={'human':core}
    if t=='Artery': forms['transfer']=variants['proposed_artery_transfer']
    results={}
    frame(out/'inputs.parquet',x)
    for name,cols in forms.items():
        d,p=learn(x,cols,train,valid,spec['graph_local_seeds'][0])
        d.update(tissue=t,picture_slots=slotlist,design=sha(lock))
        path=out/(name+'.json')
        save(path,d)
        saved=read(path)
        replay=frozen_apply(saved,x)
        h=saved['threshold']
        err=float(np.max(np.abs(p-replay)))
        check(err<1e-12 and np.array_equal(p>=h,replay>=h),'disk replay')
        f1=f1_score(x.label[valid],p[valid]>=h)
        check(abs(f1-d['selection_f1'])<1e-12,'F1')
        results[name]=dict(validation_auroc=roc_auc_score(x.label[valid],p[valid]),validation_f1=f1,
                           replay_error=err,columns=len(cols),threshold=h)
        frame(out/(name+'_scores.parquet'),x[ID].assign(probability=p,prediction=(p>=h).astype(int),threshold=h))
    save(out/'complete.json',dict(selection_only=results,hashes={p.name:sha(p) for p in out.iterdir() if p.name!='complete.json'}))
    print(t,results,flush=True)
def run(t):
    check(t in T,t)
    out=B/'models/final'/t
    out.mkdir(parents=True,exist_ok=True)
    path=IN/f'{t}_base.parquet'
    meta=read(IN/f'{t}_replay.json')
    check(len(meta['checks'])==10,t)
    pin(path,meta['sha256'])
    x=pd.read_parquet(path)
    x['real_picture'],slots=average_jobs(x,t,'final_picture','published')
    export(t,annotate(t,x),out,slots)
if __name__=='__main__':run(sys.argv[1])
